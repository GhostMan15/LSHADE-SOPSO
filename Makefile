#   make              build sopso_cec17
#   make run          run all functions for each DIMS (default 10 30 50)
#   make test         quick check: D=10, F1-F5, 2 runs
#   make clean        remove the binary and the CSV results

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -Ofast #-fopenmp
DIMS     ?= 10 30 50
FUNCS    ?= all
RUNS     ?= 51
NP       ?= 100

TARGET = sopso_cec17
SRCS   = sopso.cpp sopso_cec17.cpp cec17_test_fast_pow.cpp

.PHONY: all run test clean

all: $(TARGET)

$(TARGET): $(SRCS) sopso.hpp
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

run: $(TARGET)
	for d in $(DIMS); do ./$(TARGET) $$d $(FUNCS) $(RUNS) $(NP) & done; wait

test: $(TARGET)
	./$(TARGET) 10 1-5 2 100

clean:
	rm -f $(TARGET) results/sopso_D*_summary.csv
