package com.margelo.nitro.vibenet

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.margelo.nitro.core.Promise
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

// Label order from vibenet/__init__.py:
// ['acousticness', 'danceability', 'energy', 'instrumentalness', 'liveness', 'speechiness', 'valence']
// LIKELIHOODS (sigmoid): acousticness[0], instrumentalness[3], liveness[4]
private val label_is_likelihood = booleanArrayOf(true, false, false, true, true, false, false)

class HybridVibenet : HybridVibenetSpec() {

    private val ort_session: OrtSession

    init {
        val ctx = requireNotNull(app_context) { "app_context not set — ensure NitroVibenetPackage is registered" }
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions()
        val model_bytes = ctx.assets.open("vibenet.onnx").readBytes()
        ort_session = env.createSession(model_bytes, opts)
    }

    override fun predict(file_path: String): Promise<PredictionResult> {
        return Promise.async {
            val audio = AudioProcessor.load_audio(file_path)
            val mel = AudioProcessor.extract_mel(audio, 16000)

            val n_mels = mel.size
            val n_frames = mel[0].size

            // Shape: (1, n_mels, n_frames)
            val shape = longArrayOf(1, n_mels.toLong(), n_frames.toLong())
            val flat = FloatArray(n_mels * n_frames)
            for (m in 0 until n_mels) {
                for (t in 0 until n_frames) {
                    flat[m * n_frames + t] = mel[m][t]
                }
            }

            val env = OrtEnvironment.getEnvironment()
            val tensor = OnnxTensor.createTensor(env, flat, shape)
            val inputs = mapOf("x" to tensor)
            val output = ort_session.run(inputs)
            val logits_tensor = output[0].value as Array<FloatArray>
            val logits = logits_tensor[0]

            tensor.close()
            output.close()

            PredictionResult(
                acousticness = apply_activation(logits[0], label_is_likelihood[0]).toDouble(),
                danceability = apply_activation(logits[1], label_is_likelihood[1]).toDouble(),
                energy = apply_activation(logits[2], label_is_likelihood[2]).toDouble(),
                instrumentalness = apply_activation(logits[3], label_is_likelihood[3]).toDouble(),
                liveness = apply_activation(logits[4], label_is_likelihood[4]).toDouble(),
                speechiness = apply_activation(logits[5], label_is_likelihood[5]).toDouble(),
                valence = apply_activation(logits[6], label_is_likelihood[6]).toDouble()
            )
        }
    }

    companion object {
        var app_context: Context? = null
    }
}

private fun apply_activation(logit: Float, is_likelihood: Boolean): Float {
    return if (is_likelihood) {
        1f / (1f + exp(-logit))
    } else {
        min(1f, max(0f, logit))
    }
}
