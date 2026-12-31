# make, make check, make gate
OUT = build
FLAGS = -std=c++20 -O2 -g -Wall -Wextra -Werror -Wshadow -Wconversion -Isrc
LINK = -framework Foundation -framework Metal -framework IOKit -framework CoreFoundation -framework CoreGraphics -framework Accelerate
PARTS = $(patsubst %,$(OUT)/%.o,pieces copy json gguf unicode tokenizer reader store shelf watch gpu kernels model cores batch talk server compare trials)

all: $(OUT)/rowhide

$(OUT)/%.o: src/%.cpp $(wildcard src/*.h) Makefile
	@mkdir -p $(OUT)
	clang++ $(FLAGS) -c $< -o $@

$(OUT)/cores.o: FLAGS += -DACCELERATE_NEW_LAPACK -O3

$(OUT)/%.o: src/%.mm $(wildcard src/*.h) Makefile
	@mkdir -p $(OUT)
	clang++ $(FLAGS) -fobjc-arc -c $< -o $@

# the source of the kernels becomes a part of the program, which compiles it when it starts
$(OUT)/kernels.o: src/shared.h src/kernels.metal src/batch.metal
	@mkdir -p $(OUT)
	(echo 'extern const char kKernels[] = {'; cat $^ | xxd -i; echo ', 0};') > $(OUT)/kernels.cpp
	clang++ -std=c++20 -c $(OUT)/kernels.cpp -o $@

$(OUT)/rowhide: $(OUT)/main.o $(PARTS)
	clang++ $^ $(LINK) -o $@

$(OUT)/reference: tests/reference.cpp $(OUT)/gguf.o Makefile
	clang++ $(FLAGS) -O3 $(filter %.cpp %.o,$^) -o $@

# each test needs only the parts that it tests
$(OUT)/test_pieces: $(OUT)/pieces.o
$(OUT)/test_copy: $(OUT)/copy.o $(OUT)/pieces.o $(OUT)/reader.o $(OUT)/gguf.o $(OUT)/watch.o
$(OUT)/test_json: $(OUT)/json.o
$(OUT)/test_gguf: $(OUT)/gguf.o
$(OUT)/test_tokenizer: $(OUT)/tokenizer.o $(OUT)/unicode.o $(OUT)/gguf.o
$(OUT)/test_reader: $(OUT)/reader.o
$(OUT)/test_store: $(OUT)/store.o $(OUT)/reader.o
$(OUT)/test_shelf: $(OUT)/shelf.o
$(OUT)/test_watch: $(OUT)/watch.o
$(OUT)/test_cores: $(OUT)/cores.o $(OUT)/gguf.o
$(OUT)/test_gpu: $(OUT)/gpu.o $(OUT)/kernels.o
$(OUT)/test_sampling: $(OUT)/gpu.o $(OUT)/kernels.o
$(OUT)/test_%: tests/test_%.cpp $(wildcard tests/*.h) Makefile
	clang++ $(FLAGS) $(filter %.cpp %.o,$^) $(LINK) -o $@

TESTS = $(patsubst tests/%.cpp,$(OUT)/%,$(wildcard tests/test_*.cpp))
check: $(TESTS) $(OUT)/rowhide
	for t in $(TESTS); do $$t || exit 1; done
	python3 tests/broken.py
	python3 tests/server.py
	python3 tests/gate.py

# with the real models in models/NAME/, 26 to 125 minutes for each
gate: $(OUT)/rowhide
	python3 tests/gate.py models/*/*-Q4_K_M.gguf

.PHONY: all check gate
