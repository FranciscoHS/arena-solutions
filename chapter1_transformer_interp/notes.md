### 2025-12-02
In the exercises notebook for Chapter 1.1, Transformers from Scratch, there's the following note:
* Note: input to the transformer is a sequence of *tokens* (ie integers), not vectors

This got me thinking: *why*? First, why do we convert words to tokens, and second, why do we feed the transformer tokens rather than directly the vectors latter layers will work with. I believe both of these are choices (and presumably someone made them with good reason) rather than fundamental.

Regarding the first point: the fundamental operation being performed in the word -> token -> learned embedding vector pipeline is the conversion from text to dense vector. The word -> token step is in principle not necessary, but in practice highly convenient. It allows the whole computation to be expressed as tensor operations, making it highly efficient for GPU use.

Regarding the second point: having the token -> dense vector happen 'inside' the transformer allows the parameters in the embedding to be learned together with the rest of the matrix. This is a choice. One could have fixed embeddings, or trainable embeddings that are trained in a different process. Again - it might be (likely is!) a good choice, but it *is* a choice. I have no idea whether learnable embeddings are actually optimal parameter allocation (vs having them fixed and more learnable parameters elsewhere in the network), nor do I know if this has been empirically tested.