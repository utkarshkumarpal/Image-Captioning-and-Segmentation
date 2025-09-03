import tensorflow as tf
import pickle

# ---------------- Constants ----------------
MAX_LENGTH = 40
EMBEDDING_DIM = 512
UNITS = 512

# ---------------- Load Vocabulary ----------------
with open('saved_vocabulary/vocab_coco.file', 'rb') as f:
    vocab = pickle.load(f)  # This should be a list of strings

VOCAB_SIZE = len(vocab)

# ---------------- Tokenizer and Index Lookups ----------------
tokenizer = tf.keras.layers.TextVectorization(
    standardize=None,
    output_sequence_length=MAX_LENGTH,
    vocabulary=vocab
)

idx2word = tf.keras.layers.StringLookup(
    mask_token="",
    vocabulary=vocab,
    invert=True
)

# ---------------- CNN Encoder ----------------
def CNN_Encoder():
    inception_v3 = tf.keras.applications.InceptionV3(
        include_top=False,
        weights='imagenet'
    )
    output = inception_v3.output
    output = tf.keras.layers.Reshape((-1, output.shape[-1]))(output)
    model = tf.keras.models.Model(inputs=inception_v3.input, outputs=output)
    return model

# ---------------- Transformer Encoder ----------------
class TransformerEncoderLayer(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.layer_norm_1 = tf.keras.layers.LayerNormalization()
        self.layer_norm_2 = tf.keras.layers.LayerNormalization()
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.dense = tf.keras.layers.Dense(embed_dim, activation="relu")

    def call(self, x, training=False):
        x_norm = self.layer_norm_1(x)
        x_dense = self.dense(x_norm)
        attn_output = self.attention(query=x_dense, value=x_dense, key=x_dense, training=training)
        return self.layer_norm_2(x_dense + attn_output)

# ---------------- Embeddings ----------------
class Embeddings(tf.keras.layers.Layer):
    def __init__(self, vocab_size, embed_dim, max_len):
        super().__init__()
        self.token_embeddings = tf.keras.layers.Embedding(vocab_size, embed_dim)
        self.position_embeddings = tf.keras.layers.Embedding(max_len, embed_dim)

    def call(self, input_ids):
        length = tf.shape(input_ids)[-1]
        position_ids = tf.range(length)[tf.newaxis, :]
        return self.token_embeddings(input_ids) + self.position_embeddings(position_ids)

# ---------------- Transformer Decoder ----------------
class TransformerDecoderLayer(tf.keras.layers.Layer):
    def __init__(self, embed_dim, units, num_heads):
        super().__init__()
        self.embedding = Embeddings(VOCAB_SIZE, embed_dim, MAX_LENGTH)
        self.attention_1 = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.attention_2 = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.layernorm_1 = tf.keras.layers.LayerNormalization()
        self.layernorm_2 = tf.keras.layers.LayerNormalization()
        self.layernorm_3 = tf.keras.layers.LayerNormalization()
        self.ffn_layer_1 = tf.keras.layers.Dense(units, activation="relu")
        self.ffn_layer_2 = tf.keras.layers.Dense(embed_dim)
        self.out = tf.keras.layers.Dense(VOCAB_SIZE, activation="softmax")
        self.dropout_1 = tf.keras.layers.Dropout(0.3)
        self.dropout_2 = tf.keras.layers.Dropout(0.3)

    def get_causal_attention_mask(self, inputs):
        seq_len = tf.shape(inputs)[1]
        i = tf.range(seq_len)[:, tf.newaxis]
        j = tf.range(seq_len)
        mask = tf.cast(i >= j, dtype=tf.float32)
        mask = tf.reshape(mask, (1, seq_len, seq_len))
        return mask

    def call(self, input_ids, encoder_output, training=False, mask=None):
        embeddings = self.embedding(input_ids)

        causal_mask = self.get_causal_attention_mask(embeddings)
        if mask is not None:
            padding_mask = tf.cast(mask[:, tf.newaxis, :], tf.float32)
            combined_mask = tf.minimum(causal_mask, padding_mask)
        else:
            combined_mask = causal_mask

        # Self-attention
        attn1 = self.attention_1(query=embeddings, value=embeddings, key=embeddings,
                                 attention_mask=combined_mask, training=training)
        out1 = self.layernorm_1(embeddings + attn1)

        # Cross-attention
        attn2 = self.attention_2(query=out1, value=encoder_output, key=encoder_output,
                                 attention_mask=None, training=training)
        out2 = self.layernorm_2(out1 + attn2)

        # Feed-forward
        ffn = self.ffn_layer_1(out2)
        ffn = self.dropout_1(ffn, training=training)
        ffn = self.ffn_layer_2(ffn)
        ffn = self.layernorm_3(ffn + out2)
        ffn = self.dropout_2(ffn, training=training)

        preds = self.out(ffn)
        return preds

# ---------------- Full Image Captioning Model ----------------
@tf.keras.utils.register_keras_serializable()
class ImageCaptioningModel(tf.keras.Model):
    def __init__(self, cnn_model, encoder, decoder):
        super().__init__()
        self.cnn_model = cnn_model
        self.encoder = encoder
        self.decoder = decoder

    def call(self, inputs):
        img, captions = inputs
        img_embed = self.cnn_model(img)
        encoder_out = self.encoder(img_embed)
        preds = self.decoder(captions, encoder_out)
        return preds

# ---------------- Helper to build model ----------------
def get_caption_model():
    cnn_model = CNN_Encoder()
    encoder = TransformerEncoderLayer(EMBEDDING_DIM, num_heads=1)
    decoder = TransformerDecoderLayer(EMBEDDING_DIM, UNITS, num_heads=8)
    model = ImageCaptioningModel(cnn_model=cnn_model, encoder=encoder, decoder=decoder)
    return model





