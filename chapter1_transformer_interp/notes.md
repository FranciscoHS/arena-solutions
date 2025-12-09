## 2025-12-09
Yesterday and today I implemented LayerNorm, Embed, and got started thinking about PosEmbed. These are all fairly simple operations and I understand what they're doing in linear algebra terms. However, the translation to torch tensors is still not obvious to me! Work in progress, need to keep practicing.

On the need for PosEmbed: a transformer's architecture, and the attention mechanism in particular, has no concept of position; it is equivariant. It cannot distinguish "The man bit the dog" and "The dog bit the man" - they're the same input tokens! However, these sentences obviously mean different things. The positional encoding adds one vector for each input token (directly summed to the residual elementwise) so as to allow the model to distinguish them. These vectors are usually learned in modern transformer architectures. 

## 2025-12-03
Annotated picture of a transformer architecture: https://raw.githubusercontent.com/chloeli-15/ARENA_img/main/img/transformer-full-updated.png. Seems valuable for future reference.

From the exercise notebook: "Usually the MLP layers make up a much larger fraction of the model's total parameter count than attention layers (often around 2/3 although this varies between architectures), which makes sense since processing the information is a bigger task than just moving it around." I am not sure I really agree with this. 'just moving it around' undersells what attention heads do IMO, and figuring out *how* to move information around to make sense of language strikes me as hard. Further, there's only a factor of two difference between amount of parameters for MLPs vs attention heads, so the claim "MLP layers make up a much larger fraction of the model's total parameter count than attention layers" is overstated. On a related note, I would expect there to be a range of these ratios that give decent results - I don't expect there to be anything magical about the 2/3 - 1/3 split.

From the exercise notebook: "This is neatly illustrated by the logit lens. Rather than getting predictions from the residual stream at the very end of the model, we can take the value of the residual stream midway through the model and convert it to a distribution over tokens. When we do this, we find surprisingly coherent predictions, especially in the last few layers before the end."
Not sure how surprising this is - depends on what you mean by last few layers. If it's really close to the end, then sure, most of the work must have already been done. If not, then I agree it's surprising, and would make me very curious what the last layers actually *are* doing, if you can already get coherent output without them. Maybe I'm overthinking an offhand statement :)

The residual stream is like the working memory of the transformer for a single input.

Transformers are causal in the sense that, in training, the prediction for token $i$ is only allowed to depend on tokens up until $i$, not the ones that come after it in the sequence. This is ensured by the application of a 'causal mask' during the attention score computation step which effectively kills the attention for tokens after the token being predicted.

The reason transformers output logits rather than probabilities is numerical stability. Soft-maxing the logits to get probabilities can result in very small values for unlikely classes, and computing loss implies taking the log, which is problematic for numbers close to zero.

Vocabulary size is a hyperparameter. A larger vocabulary means shorter sequences (and vice-versa), because the same amount of words can typically be broken down into less tokens. Shorter sequences are good from a computational economy perspective, as the complexity of a transformer's computation grows quadratically with the length of the sequence. This scaling comes from the self-attention mechanism, which implies computing attention from every token to every token. On the other hand, a smaller vocabulary means you get more reliable statistics per token, so there's a trade-off here.

### 2025-12-02
In the exercises notebook for Chapter 1.1, Transformers from Scratch, there's the following note:
* Note: input to the transformer is a sequence of *tokens* (ie integers), not vectors

This got me thinking: *why*? First, why do we convert words to tokens, and second, why do we feed the transformer tokens rather than directly the vectors latter layers will work with. I believe both of these are choices (and presumably someone made them with good reason) rather than fundamental.

Regarding the first point: the fundamental operation being performed in the word -> token -> learned embedding vector pipeline is the conversion from text to dense vector. The word -> token step is in principle not necessary, but in practice highly convenient. It allows the whole computation to be expressed as tensor operations, making it highly efficient for GPU use.

Regarding the second point: having the token -> dense vector happen 'inside' the transformer allows the parameters in the embedding to be learned together with the rest of the matrix. This is a choice. One could have fixed embeddings, or trainable embeddings that are trained in a different process. Again - it might be (likely is!) a good choice, but it *is* a choice. I have no idea whether learnable embeddings are actually optimal parameter allocation (vs having them fixed and more learnable parameters elsewhere in the network), nor do I know if this has been empirically tested.