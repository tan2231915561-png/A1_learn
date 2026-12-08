CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -std=c11
CPPFLAGS += -I.
LDFLAGS +=

TARGET := gogo_rk3566_policy_server
SRCS := policy_server.c gogo_policy_fp32.c models/a1_policy_model_fp32.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) gogo_policy_fp32.h models/a1_policy_model_fp32.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)
