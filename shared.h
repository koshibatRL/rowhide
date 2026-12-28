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

#define MOST_CHOSEN 32
#define MOST_EXPERTS 256
#define UNIT 32  // bytes; places of experts are multiples of it
#define NEVER -1e30f  // a score that is as good as none; fast math does not know infinity

// An expert that takes part in this step: where its three matrices are, in units, and its weight.
struct Chosen {
  unsigned int gate, up, down;
  float weight;
};

struct Product {
  int width, rows;  // of the matrix
  int row_bytes;
  float eps;
};

struct Pick {
  int experts, chosen;
  int shared;  // 1 if places has one more entry, for an expert that always takes part
  float scale;
};

struct Attend {
  int heads, shared_by;  // queries, and how many of them use the same key
  int at;                // the position of this token
  int row;               // numbers in a row of the cache
  float base;            // of the rotation
  float scale;           // 1/sqrt(numbers in a head)
  float eps;
};

struct Best {
  float score;
  int token;
};
