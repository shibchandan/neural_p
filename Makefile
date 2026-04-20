# =============================================================================
# Makefile — Model D  (Wide + Batch Norm Neural Network in C++)
# =============================================================================

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic

# Use -O3 for maximum speed on training runs
FAST     := -std=c++17 -O3 -march=native -Wall

TARGET   := model_d
DEMO     := demo
SRCS     := main.cpp network.cpp
DEMO_SRCS := demo.cpp network.cpp
HDRS     := matrix.h mnist_loader.h network.h

.PHONY: all fast clean run demo

# ── Default build ──────────────────────────────────────────────────────────────
all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRCS)
	@echo "Build OK: ./$(TARGET)"

# ── Demo build (loads model_d_weights.txt and shows predictions) ─────────────
demo: $(DEMO_SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $(DEMO) $(DEMO_SRCS)
	@echo "Demo build OK: ./$(DEMO)"

# ── Optimised build ────────────────────────────────────────────────────────────
fast:
	$(CXX) $(FAST) -o $(TARGET) $(SRCS)
	@echo "Fast build OK: ./$(TARGET)"

# ── Run with default data directory ───────────────────────────────────────────
run: $(TARGET)
	./$(TARGET) ./data/

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	rm -f $(TARGET) $(DEMO) model_d_weights.txt
