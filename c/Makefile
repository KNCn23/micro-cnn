# micro-cnn — C inference engine build
CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm

demo: demo.c micro_cnn.c micro_cnn.h model_data.h test_data.h
	$(CC) $(CFLAGS) demo.c micro_cnn.c -o demo $(LDFLAGS)

# Build and run the bit-exact self-check (exit non-zero on any mismatch).
.PHONY: check run clean
run: demo
	./demo

check: demo
	./demo

clean:
	rm -f demo
