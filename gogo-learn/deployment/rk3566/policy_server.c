#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "gogo_policy_fp32.h"

#define GOGO_REQ_MAGIC 0x474f4751u
#define GOGO_RESP_MAGIC 0x474f4752u
#define GOGO_DEFAULT_PORT 9090
#define GOGO_BACKLOG 4

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    float obs[GOGO_RK_POLICY_OBS_DIM];
} gogo_policy_request_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint32_t checksum;
    uint32_t inference_us;
    float actions[GOGO_RK_POLICY_ACTION_DIM];
} gogo_policy_response_t;

static volatile sig_atomic_t stop_requested = 0;

static void handle_signal(int signum)
{
    (void)signum;
    stop_requested = 1;
}

static uint64_t monotonic_us(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000ull + (uint64_t)now.tv_nsec / 1000ull;
}

static int read_exact(int fd, void *dst, size_t size)
{
    uint8_t *bytes = (uint8_t *)dst;
    size_t offset = 0;
    while (offset < size) {
        ssize_t count = recv(fd, bytes + offset, size - offset, 0);
        if (count == 0) {
            return 0;
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        offset += (size_t)count;
    }
    return 1;
}

static int write_exact(int fd, const void *src, size_t size)
{
    const uint8_t *bytes = (const uint8_t *)src;
    size_t offset = 0;
    while (offset < size) {
        ssize_t count = send(fd, bytes + offset, size - offset, MSG_NOSIGNAL);
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        offset += (size_t)count;
    }
    return 0;
}

static int sync_to_request(int fd)
{
    uint32_t window = 0;
    uint8_t byte = 0;
    while (!stop_requested) {
        int status = read_exact(fd, &byte, 1);
        if (status <= 0) {
            return status;
        }
        window = (window >> 8) | ((uint32_t)byte << 24);
        if (window == GOGO_REQ_MAGIC) {
            return 1;
        }
    }
    return 0;
}

static int create_server_socket(int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        perror("socket");
        return -1;
    }

    int enabled = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));

    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons((uint16_t)port);

    if (bind(fd, (struct sockaddr *)&address, sizeof(address)) != 0) {
        perror("bind");
        close(fd);
        return -1;
    }
    if (listen(fd, GOGO_BACKLOG) != 0) {
        perror("listen");
        close(fd);
        return -1;
    }
    return fd;
}

static void serve_client(int client_fd, const char *client_name)
{
    gogo_policy_request_t request;
    gogo_policy_response_t response;
    float obs[GOGO_RK_POLICY_OBS_DIM];
    float actions[GOGO_RK_POLICY_ACTION_DIM];
    uint64_t packets = 0;

    printf("[GOGO][RK3566] client connected from %s\n", client_name);
    fflush(stdout);

    while (!stop_requested) {
        int status = sync_to_request(client_fd);
        if (status <= 0) {
            break;
        }

        request.magic = GOGO_REQ_MAGIC;
        status = read_exact(client_fd, ((uint8_t *)&request) + sizeof(request.magic),
                            sizeof(request) - sizeof(request.magic));
        if (status <= 0) {
            break;
        }

        response.magic = GOGO_RESP_MAGIC;
        response.seq = request.seq;
        response.checksum = GOGO_RK_POLICY_CHECKSUM;

        memcpy(obs, request.obs, sizeof(obs));
        uint64_t start_us = monotonic_us();
        gogo_rk_policy_run(obs, actions);
        response.inference_us = (uint32_t)(monotonic_us() - start_us);
        memcpy(response.actions, actions, sizeof(actions));

        if (write_exact(client_fd, &response, sizeof(response)) != 0) {
            break;
        }

        packets += 1;
        if (packets % 500 == 0) {
            printf("[GOGO][RK3566] packets=%llu last_inf_us=%u\n", (unsigned long long)packets,
                   response.inference_us);
            fflush(stdout);
        }
    }

    printf("[GOGO][RK3566] client disconnected from %s packets=%llu\n", client_name, (unsigned long long)packets);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    int port = GOGO_DEFAULT_PORT;
    if (argc > 1) {
        port = atoi(argv[1]);
        if (port <= 0 || port > 65535) {
            fprintf(stderr, "invalid port: %s\n", argv[1]);
            return 2;
        }
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    int server_fd = create_server_socket(port);
    if (server_fd < 0) {
        return 1;
    }

    printf("[GOGO][RK3566] ready backend=fp32_c port=%d obs=%d action=%d checksum=0x%08x\n", port,
           GOGO_RK_POLICY_OBS_DIM, GOGO_RK_POLICY_ACTION_DIM, GOGO_RK_POLICY_CHECKSUM);
    printf("[GOGO][RK3566] checkpoint=%s\n", gogo_rk_policy_checkpoint);
    fflush(stdout);

    while (!stop_requested) {
        struct sockaddr_in client_address;
        socklen_t client_len = sizeof(client_address);
        int client_fd = accept(server_fd, (struct sockaddr *)&client_address, &client_len);
        if (client_fd < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("accept");
            break;
        }

        int enabled = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled));

        char client_name[64];
        const char *converted = inet_ntop(AF_INET, &client_address.sin_addr, client_name, sizeof(client_name));
        serve_client(client_fd, converted ? client_name : "unknown");
        close(client_fd);
    }

    close(server_fd);
    return 0;
}
