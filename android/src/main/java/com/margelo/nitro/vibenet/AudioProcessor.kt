package com.margelo.nitro.vibenet

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

private const val TARGET_SAMPLE_RATE = 16000
private const val N_FFT = 1024
private const val HOP_LENGTH = 320
private const val WIN_LENGTH = 640
private const val N_MELS = 128
private const val FMIN = 0.0
private const val FMAX = 8000.0

object AudioProcessor {

    fun load_audio(path: String): FloatArray {
        val extractor = MediaExtractor()
        extractor.setDataSource(path)

        var audio_track_index = -1
        var source_sample_rate = TARGET_SAMPLE_RATE
        var channel_count = 1

        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith("audio/")) {
                audio_track_index = i
                source_sample_rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                channel_count = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                break
            }
        }
        check(audio_track_index >= 0) { "No audio track found in: $path" }

        extractor.selectTrack(audio_track_index)
        val format = extractor.getTrackFormat(audio_track_index)
        val mime = format.getString(MediaFormat.KEY_MIME)!!

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val pcm_samples = mutableListOf<Float>()
        val buffer_info = MediaCodec.BufferInfo()
        var eos = false

        while (!eos) {
            val input_index = codec.dequeueInputBuffer(10000)
            if (input_index >= 0) {
                val input_buffer = codec.getInputBuffer(input_index)!!
                val sample_size = extractor.readSampleData(input_buffer, 0)
                if (sample_size < 0) {
                    codec.queueInputBuffer(input_index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    eos = true
                } else {
                    val pts = extractor.sampleTime
                    codec.queueInputBuffer(input_index, 0, sample_size, pts, 0)
                    extractor.advance()
                }
            }

            val output_index = codec.dequeueOutputBuffer(buffer_info, 10000)
            if (output_index >= 0) {
                val output_buffer = codec.getOutputBuffer(output_index)!!
                output_buffer.order(ByteOrder.nativeOrder())
                val output_format = codec.getOutputFormat(output_index)
                val encoding = if (output_format.containsKey(MediaFormat.KEY_PCM_ENCODING))
                    output_format.getInteger(MediaFormat.KEY_PCM_ENCODING) else 2 // 2 = PCM_16BIT

                val bytes = ByteArray(buffer_info.size)
                output_buffer.position(buffer_info.offset)
                output_buffer.get(bytes)

                val samples = decode_pcm_to_mono_float(bytes, channel_count, encoding)
                pcm_samples.addAll(samples.toList())
                codec.releaseOutputBuffer(output_index, false)
            }
        }

        codec.stop()
        codec.release()
        extractor.release()

        val raw = pcm_samples.toFloatArray()
        return if (source_sample_rate != TARGET_SAMPLE_RATE) resample(raw, source_sample_rate, TARGET_SAMPLE_RATE) else raw
    }

    private fun decode_pcm_to_mono_float(bytes: ByteArray, channels: Int, encoding: Int): FloatArray {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return when (encoding) {
            3 -> { // PCM_FLOAT
                val floats = FloatArray(bytes.size / 4)
                for (i in floats.indices) floats[i] = buf.float
                mix_down_to_mono(floats, channels)
            }
            else -> { // PCM_16BIT (encoding == 2)
                val shorts = ShortArray(bytes.size / 2)
                for (i in shorts.indices) shorts[i] = buf.short
                val floats = FloatArray(shorts.size) { shorts[it] / 32768f }
                mix_down_to_mono(floats, channels)
            }
        }
    }

    private fun mix_down_to_mono(samples: FloatArray, channels: Int): FloatArray {
        if (channels == 1) return samples
        val mono = FloatArray(samples.size / channels)
        for (i in mono.indices) {
            var sum = 0f
            for (c in 0 until channels) sum += samples[i * channels + c]
            mono[i] = sum / channels
        }
        return mono
    }

    private fun resample(input: FloatArray, from_rate: Int, to_rate: Int): FloatArray {
        val ratio = from_rate.toDouble() / to_rate.toDouble()
        val output_length = (input.size / ratio).toInt()
        val output = FloatArray(output_length)
        for (i in 0 until output_length) {
            val pos = i * ratio
            val lo = pos.toInt().coerceIn(0, input.size - 1)
            val hi = (lo + 1).coerceIn(0, input.size - 1)
            val frac = (pos - lo).toFloat()
            output[i] = input[lo] * (1f - frac) + input[hi] * frac
        }
        return output
    }

    fun extract_mel(y: FloatArray, sr: Int): Array<FloatArray> {
        val hann_window = make_hann_window(WIN_LENGTH)
        val mel_fb = make_mel_filterbank()
        val half_fft = N_FFT / 2 + 1

        val n_frames = ((y.size - WIN_LENGTH) / HOP_LENGTH) + 1
        if (n_frames <= 0) return Array(N_MELS) { FloatArray(1) }

        val mel_spec = Array(N_MELS) { FloatArray(n_frames) }
        val frame_real = FloatArray(N_FFT)
        val frame_imag = FloatArray(N_FFT)
        val power = FloatArray(half_fft)

        for (frame_idx in 0 until n_frames) {
            val start = frame_idx * HOP_LENGTH

            for (i in 0 until WIN_LENGTH) frame_real[i] = y[start + i] * hann_window[i]
            for (i in WIN_LENGTH until N_FFT) frame_real[i] = 0f
            frame_imag.fill(0f)

            fft_inplace(frame_real, frame_imag)

            for (k in 0 until half_fft) {
                power[k] = frame_real[k] * frame_real[k] + frame_imag[k] * frame_imag[k]
            }

            for (m in 0 until N_MELS) {
                var val_sum = 0f
                val row = mel_fb[m]
                for (k in 0 until half_fft) val_sum += row[k] * power[k]
                mel_spec[m][frame_idx] = val_sum
            }
        }

        return power_to_db(mel_spec, n_frames)
    }

    private fun make_hann_window(length: Int): FloatArray {
        return FloatArray(length) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / length))).toFloat()
        }
    }

    private fun make_mel_filterbank(): Array<FloatArray> {
        val half_fft = N_FFT / 2 + 1

        fun hz_to_mel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun mel_to_hz(mel: Double) = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

        val mel_min = hz_to_mel(FMIN)
        val mel_max = hz_to_mel(FMAX)
        val mel_points = DoubleArray(N_MELS + 2) { i ->
            mel_to_hz(mel_min + i * (mel_max - mel_min) / (N_MELS + 1))
        }
        val fft_freqs = DoubleArray(half_fft) { k -> k * TARGET_SAMPLE_RATE.toDouble() / N_FFT }

        return Array(N_MELS) { m ->
            val f_left = mel_points[m]
            val f_center = mel_points[m + 1]
            val f_right = mel_points[m + 2]
            FloatArray(half_fft) { k ->
                val freq = fft_freqs[k]
                when {
                    freq in f_left..f_center -> ((freq - f_left) / (f_center - f_left)).toFloat()
                    freq > f_center && freq <= f_right -> ((f_right - freq) / (f_right - f_center)).toFloat()
                    else -> 0f
                }
            }
        }
    }

    private fun fft_inplace(real: FloatArray, imag: FloatArray) {
        val n = real.size
        // Bit-reversal permutation
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                var tmp = real[i]; real[i] = real[j]; real[j] = tmp
                tmp = imag[i]; imag[i] = imag[j]; imag[j] = tmp
            }
        }
        // Cooley-Tukey FFT
        var length = 2
        while (length <= n) {
            val half = length / 2
            val angle = -2.0 * PI / length
            val w_re = cos(angle).toFloat()
            val w_im = sin(angle).toFloat()
            var k = 0
            while (k < n) {
                var wr = 1f
                var wi = 0f
                for (m in 0 until half) {
                    val ur = real[k + m]
                    val ui = imag[k + m]
                    val vr = real[k + m + half] * wr - imag[k + m + half] * wi
                    val vi = real[k + m + half] * wi + imag[k + m + half] * wr
                    real[k + m] = ur + vr
                    imag[k + m] = ui + vi
                    real[k + m + half] = ur - vr
                    imag[k + m + half] = ui - vi
                    val new_wr = wr * w_re - wi * w_im
                    wi = wr * w_im + wi * w_re
                    wr = new_wr
                }
                k += length
            }
            length *= 2
        }
    }

    private fun power_to_db(mel_spec: Array<FloatArray>, n_frames: Int): Array<FloatArray> {
        val amin = 1e-10f
        val top_db = 80f
        val result = Array(N_MELS) { m -> mel_spec[m].copyOf() }
        var global_max = Float.NEGATIVE_INFINITY

        for (m in 0 until N_MELS) {
            for (t in 0 until n_frames) {
                val db = 10f * log10(max(amin, mel_spec[m][t]))
                result[m][t] = db
                if (db > global_max) global_max = db
            }
        }

        val floor_val = global_max - top_db
        for (m in 0 until N_MELS) {
            for (t in 0 until n_frames) {
                if (result[m][t] < floor_val) result[m][t] = floor_val
            }
        }

        return result
    }
}
