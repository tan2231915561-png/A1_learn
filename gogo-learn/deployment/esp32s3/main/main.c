#include <stdint.h>
#include <string.h>

#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gogo_policy.h"

#define GOGO_REQ_MAGIC 0x474f4751u
#define GOGO_RESP_MAGIC 0x474f4752u
#define GOGO_USB_BUF_SIZE 1024
#define GOGO_READ_TIMEOUT_TICKS pdMS_TO_TICKS(1000)
#define GOGO_WRITE_TIMEOUT_TICKS pdMS_TO_TICKS(100)

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    float obs[GOGO_POLICY_OBS_DIM];
} gogo_policy_request_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint32_t checksum;
    uint32_t inference_us;
    float actions[GOGO_POLICY_ACTION_DIM];
} gogo_policy_response_t;

static const char *TAG = "gogo_policy_server";

static int read_exact(uint8_t *dst, size_t size)
{
    size_t offset = 0;
    while (offset < size) {
        int read = usb_serial_jtag_read_bytes(dst + offset, size - offset, GOGO_READ_TIMEOUT_TICKS);
        if (read <= 0) {
            return -1;
        }
        offset += (size_t)read;
    }
    return 0;
}

static int write_exact(const uint8_t *src, size_t size)
{
    size_t offset = 0;
    while (offset < size) {
        int written = usb_serial_jtag_write_bytes(src + offset, size - offset, GOGO_WRITE_TIMEOUT_TICKS);
        if (written <= 0) {
            return -1;
        }
        offset += (size_t)written;
    }
    usb_serial_jtag_wait_tx_done(GOGO_WRITE_TIMEOUT_TICKS);
    return 0;
}

static void sync_to_request(void)
{
    uint32_t window = 0;
    uint8_t byte = 0;
    while (window != GOGO_REQ_MAGIC) {
        int read = usb_serial_jtag_read_bytes(&byte, 1, portMAX_DELAY);
        if (read == 1) {
            window = (window >> 8) | ((uint32_t)byte << 24);
        }
    }
}

void app_main(void)
{
    static gogo_policy_request_t request;
    static gogo_policy_response_t response;
    static float obs[GOGO_POLICY_OBS_DIM];
    static float actions[GOGO_POLICY_ACTION_DIM];

    esp_log_level_set("*", ESP_LOG_WARN);
    esp_log_level_set(TAG, ESP_LOG_INFO);

    usb_serial_jtag_driver_config_t usb_cfg = {
        .tx_buffer_size = GOGO_USB_BUF_SIZE,
        .rx_buffer_size = GOGO_USB_BUF_SIZE,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));

    ESP_LOGI(TAG, "ready obs=%d action=%d checksum=0x%08x", GOGO_POLICY_OBS_DIM, GOGO_POLICY_ACTION_DIM,
             GOGO_POLICY_CHECKSUM);
    ESP_LOGI(TAG, "checkpoint=%s", gogo_policy_checkpoint);

    while (true) {
        sync_to_request();
        request.magic = GOGO_REQ_MAGIC;
        if (read_exact(((uint8_t *)&request) + sizeof(request.magic), sizeof(request) - sizeof(request.magic)) != 0) {
            continue;
        }

        response.magic = GOGO_RESP_MAGIC;
        response.seq = request.seq;
        response.checksum = GOGO_POLICY_CHECKSUM;

        memcpy(obs, request.obs, sizeof(obs));

        int64_t start_us = esp_timer_get_time();
        gogo_policy_run(obs, actions);
        response.inference_us = (uint32_t)(esp_timer_get_time() - start_us);
        memcpy(response.actions, actions, sizeof(actions));

        if (write_exact((const uint8_t *)&response, sizeof(response)) != 0) {
            vTaskDelay(pdMS_TO_TICKS(1));
        }
    }
}
