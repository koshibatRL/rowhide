// What the program tells the kernels, see kernels.metal. C++ and Metal read this file alike.

// Numbers of the function constants
#define AS_NSG 0    // simdgroups in a threadgroup
#define AS_NORM 1   // the input still lacks the scale of its norm
#define AS_ADD 2    // add r to the result
#define AS_READY 3  // prepare the result for a norm
#define AS_WIDTH 4  // numbers in the input of a product
#define AS_GATE 5   // attention: multiply the result with sigmoid(gate)
#define AS_QK 6     // attention: queries and keys get a norm
#define AS_CHOSEN 7 // experts in a step, the shared one included
#define AS_NEIGHBORS 12  // attention: the positions turn the pairs (0, 1), (2, 3) .. of a head

#define MOST_CHOSEN 32
#define MOST_EXPERTS 256
#define UNIT 32  // bytes; places of experts are multiples of it
#define KEPT_INPUTS 32  // a convolution keeps those of the last tokens; a power of 2
#define BLOCK 256       // tokens; what a text leaves in the cache can go to the SSD in such parts
#define NEVER -1e30f  // a score that is as good as none; fast math does not know infinity

// Where a convolution keeps its input of a token. The last ones take turns, but the last two of each
// block stay, so that a text can go on from the end of any block. The two before the first token
// have a place as well, which always holds zeros.
static inline bool stays(int position) { return (position & (BLOCK - 1)) >= BLOCK - 2; }
static inline int kept_row(int position) {
  return stays(position) ? KEPT_INPUTS + 2*(position/BLOCK + (position < 0 ? 0 : 1)) + (position & 1)
                         : position & (KEPT_INPUTS - 1);
}

// An expert that takes part in this step: where its three matrices are, in units, and its weight.
struct Chosen {
  unsigned int gate, up, down;
  float weight;
};

struct Product {
  int width, rows;  // of the matrix
  int row_bytes;
  float eps;
  unsigned int second;  // places of experts from here on, in units, count from the second start
};

struct Convolve {
  int width, rows;  // of the matrix
  int row_bytes;
  float eps;
  int at;  // the position of this token
};

struct Pick {
  int experts, chosen;
  int shared;  // 1 if places has one more entry, for an expert that always takes part
  int softmax;  // 1 for models that weigh the experts with it, and have no bias
  float scale;
};

struct Attend {
  int heads, shared_by;  // queries, and how many of them use the same key
  int at;                // the position of this token
  int row;               // numbers in a row of the cache
  float scale;           // 1/sqrt(numbers in a head)
  float eps;
};

struct Best {
  float score;
  int token;
};

struct Draw {
  int words;
  float temperature;
  float margin;          // a token takes part if its score is no further below the best one
  int at;                // the position of the new token; it and the seed give the random numbers
  unsigned int seed[2];
};

// ------------------------------------------------- for many tokens at once, see batch.metal

#define AS_BLOCKS 8  // tokens in a tile, divided by 16
#define AS_GLU 9     // two matrices, and SiLU(first)*second as the result
#define AS_LISTED 10 // the tokens of a tile are named in a list
#define AS_WHAT 11   // what to turn: 0 queries, 1 keys; 2 only keeps values
#define TILE 64      // tokens

// Up to 64 tokens that need the same matrices. The places are in units, as in Chosen.
struct Tile {
  unsigned int gate, up, down;
  int first, count;  // of the inputs and results
};

struct Many {
  int width, rows, row_bytes;
  unsigned int second;  // as in Product
};

struct Norms {
  int width;
  float eps;
};

// The result of an expert for a token: where it is, and its weight.
struct Item {
  int entry;
  float weight;
};

struct AttendMany {
  int heads, shared_by;
  int at, tokens;  // the position of the first token, and how many there are
  int row;         // numbers in a row of the cache
  float scale, eps;
};
