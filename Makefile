# The engine: make, make check
OUT = build
FLAGS = -std=c++20 -O2 -g -Wall -Wextra -Werror -Wshadow -Wconversion -I.
LINK = -framework Foundation -framework Metal -framework IOKit -framework CoreFoundation -framework CoreGraphics
ENGINE = $(patsubst %,$(OUT)/%.o,gguf unicode tokenizer reader store watch gpu kernels model compare)

all: $(OUT)/engine

$(OUT)/%.o: %.cpp $(wildcard *.h)
	@mkdir -p $(OUT)
	clang++ $(FLAGS) -c $< -o $@

$(OUT)/%.o: %.mm $(wildcard *.h)
	@mkdir -p $(OUT)
	clang++ $(FLAGS) -fobjc-arc -c $< -o $@

# the source of the kernels becomes a part of the program, which compiles it when it starts
$(OUT)/kernels.o: kernels.metal shared.h
	@mkdir -p $(OUT)
	(echo 'extern const char kKernels[] = {'; cat shared.h kernels.metal | xxd -i; echo ', 0};') > $(OUT)/kernels.cpp
	clang++ -std=c++20 -c $(OUT)/kernels.cpp -o $@

$(OUT)/engine: $(OUT)/main.o $(ENGINE)
	clang++ $^ $(LINK) -o $@

$(OUT)/reference: tests/reference.cpp $(OUT)/gguf.o
	clang++ $(FLAGS) -O3 $^ -o $@

# each test needs only the parts that it tests
$(OUT)/test_gguf: $(OUT)/gguf.o
$(OUT)/test_tokenizer: $(OUT)/tokenizer.o $(OUT)/unicode.o $(OUT)/gguf.o
$(OUT)/test_reader: $(OUT)/reader.o
$(OUT)/test_store: $(OUT)/store.o $(OUT)/reader.o
$(OUT)/test_watch: $(OUT)/watch.o
$(OUT)/test_%: tests/test_%.cpp
	clang++ $(FLAGS) $^ $(LINK) -o $@

TESTS = $(patsubst tests/%.cpp,$(OUT)/%,$(wildcard tests/test_*.cpp))
check: $(TESTS) $(OUT)/engine
	for t in $(TESTS); do $$t || exit 1; done
	python3 tests/broken.py

.PHONY: all check
