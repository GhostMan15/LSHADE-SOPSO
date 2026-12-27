#   make              build sopso_cec17
#   make run          run all functions for each DIMS (default 10 20 30)
#   make test         quick check: D=10, F1-F5, 2 runs
#   make clean        remove the binary and the CSV results

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 #-fopenmp
DIMS     ?= 10 20 30
FUNCS    ?= all
RUNS     ?= 51
NP       ?= 100

TARGET = sopso_cec17
SRCS   = sopso_cec17.cpp cec17_test_fast_pow.cpp

.PHONY: all run test clean

all: $(TARGET)

$(TARGET): $(SRCS) sopso.hpp
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

run: $(TARGET)
	for d in $(DIMS); do ./$(TARGET) $$d $(FUNCS) $(RUNS) $(NP) || exit 1; done

test: $(TARGET)
	./$(TARGET) 10 1-5 2 100

clean:
	rm -f $(TARGET) sopso_D*_runs.csv sopso_D*_summary.csv
