// BNNS Graph compile-option setters that the iOS 26.2 SDK header does not
// declare but the simulator's libBNNS exports (the runtime's
// BNNSGraphNetworkConfig::CompiledBNNSGraph calls them).  Calling them from C
// uses the exact ABI (bnns_graph_compile_options_t by value).
#include <Accelerate/Accelerate.h>

extern void BNNSGraphCompileOptionsSetUpconvertMode(
    bnns_graph_compile_options_t options, int mode);
extern void BNNSGraphCompileOptionsSetPredefinedOptimizations(
    bnns_graph_compile_options_t options, int value);

void qnn_options_set_extra(bnns_graph_compile_options_t options,
                           unsigned int upconvert_mode,
                           int predefined_optimizations) {
    if (upconvert_mode != 0xFFFFFFFFu) {
        BNNSGraphCompileOptionsSetUpconvertMode(
            options, (int)upconvert_mode);
    }
    if (predefined_optimizations >= 0) {
        BNNSGraphCompileOptionsSetPredefinedOptimizations(
            options, predefined_optimizations);
    }
}
