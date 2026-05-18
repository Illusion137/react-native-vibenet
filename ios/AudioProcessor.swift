import AVFoundation
import Accelerate

enum AudioProcessorError: Error {
    case file_not_found
    case decode_failed
    case resample_failed
}

// Mel-spectrogram parameters matching vibenet/core.py
private let sample_rate: Double = 16000
private let n_fft: Int = 1024
private let hop_length: Int = 320
private let win_length: Int = 640
private let n_mels: Int = 128
private let fmin: Double = 0.0
private let fmax: Double = 8000.0

func load_audio(path: String) throws -> [Float] {
    let url = URL(fileURLWithPath: path)
    guard let audio_file = try? AVAudioFile(forReading: url) else {
        throw AudioProcessorError.file_not_found
    }

    let target_format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: sample_rate,
        channels: 1,
        interleaved: false
    )!

    guard let converter = AVAudioConverter(from: audio_file.processingFormat, to: target_format) else {
        throw AudioProcessorError.decode_failed
    }

    let source_rate = audio_file.processingFormat.sampleRate
    let source_frames = AVAudioFrameCount(audio_file.length)
    let target_frames = AVAudioFrameCount(Double(source_frames) * sample_rate / source_rate) + 1

    guard let source_buffer = AVAudioPCMBuffer(pcmFormat: audio_file.processingFormat, frameCapacity: source_frames),
          let output_buffer = AVAudioPCMBuffer(pcmFormat: target_format, frameCapacity: target_frames) else {
        throw AudioProcessorError.decode_failed
    }

    try audio_file.read(into: source_buffer)

    var error: NSError?
    var source_consumed = false
    converter.convert(to: output_buffer, error: &error) { _, status in
        if source_consumed {
            status.pointee = .noDataNow
            return nil
        }
        status.pointee = .haveData
        source_consumed = true
        return source_buffer
    }
    if error != nil { throw AudioProcessorError.resample_failed }

    let frame_count = Int(output_buffer.frameLength)
    let channel_data = output_buffer.floatChannelData![0]
    return Array(UnsafeBufferPointer(start: channel_data, count: frame_count))
}

func extract_mel(y: [Float], sr: Int) -> [[Float]] {
    let hann_window = make_hann_window(length: win_length)
    let mel_fb = make_mel_filterbank()

    let n_frames = (y.count - win_length) / hop_length + 1
    guard n_frames > 0 else { return Array(repeating: Array(repeating: 0, count: 1), count: n_mels) }

    let half_fft = n_fft / 2 + 1
    var mel_spec = Array(repeating: Array(repeating: Float(0), count: n_frames), count: n_mels)

    // FFT setup
    let log2n = vDSP_Length(log2(Float(n_fft)))
    guard let fft_setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
        return mel_spec
    }
    defer { vDSP_destroy_fftsetup(fft_setup) }

    var real = [Float](repeating: 0, count: n_fft)
    var imag = [Float](repeating: 0, count: n_fft)
    var power = [Float](repeating: 0, count: half_fft)

    for frame_idx in 0..<n_frames {
        let start = frame_idx * hop_length

        // Apply Hann window
        for i in 0..<win_length {
            real[i] = y[start + i] * hann_window[i]
        }
        for i in win_length..<n_fft {
            real[i] = 0
        }
        for i in 0..<n_fft {
            imag[i] = 0
        }

        real.withUnsafeMutableBufferPointer { real_ptr in
            imag.withUnsafeMutableBufferPointer { imag_ptr in
                var split = DSPSplitComplex(realp: real_ptr.baseAddress!, imagp: imag_ptr.baseAddress!)
                vDSP_fft_zip(fft_setup, &split, 1, log2n, FFTDirection(kFFTDirection_Forward))

                // Power spectrum: real^2 + imag^2
                vDSP_zvmags(&split, 1, &power, 1, vDSP_Length(half_fft))
            }
        }

        // Apply mel filterbank
        for mel_idx in 0..<n_mels {
            var val: Float = 0
            for bin in 0..<half_fft {
                val += mel_fb[mel_idx][bin] * power[bin]
            }
            mel_spec[mel_idx][frame_idx] = val
        }
    }

    return power_to_db(mel_spec: mel_spec, n_mels: n_mels, n_frames: n_frames)
}

private func make_hann_window(length: Int) -> [Float] {
    var window = [Float](repeating: 0, count: length)
    vDSP_hann_window(&window, vDSP_Length(length), Int32(vDSP_HANN_NORM))
    return window
}

private func make_mel_filterbank() -> [[Float]] {
    // HTK mel scale matching librosa.filters.mel
    let half_fft = n_fft / 2 + 1

    func hz_to_mel(_ hz: Double) -> Double {
        return 2595.0 * log10(1.0 + hz / 700.0)
    }

    func mel_to_hz(_ mel: Double) -> Double {
        return 700.0 * (pow(10.0, mel / 2595.0) - 1.0)
    }

    let mel_min = hz_to_mel(fmin)
    let mel_max = hz_to_mel(fmax)

    // n_mels + 2 center points
    var mel_points = [Double](repeating: 0, count: n_mels + 2)
    for i in 0..<(n_mels + 2) {
        mel_points[i] = mel_to_hz(mel_min + Double(i) * (mel_max - mel_min) / Double(n_mels + 1))
    }

    // Convert to FFT bin indices
    let fft_freqs = (0..<half_fft).map { Double($0) * sample_rate / Double(n_fft) }
    var filterbank = Array(repeating: Array(repeating: Float(0), count: half_fft), count: n_mels)

    for m in 0..<n_mels {
        let f_left = mel_points[m]
        let f_center = mel_points[m + 1]
        let f_right = mel_points[m + 2]

        for k in 0..<half_fft {
            let freq = fft_freqs[k]
            if freq >= f_left && freq <= f_center {
                filterbank[m][k] = Float((freq - f_left) / (f_center - f_left))
            } else if freq > f_center && freq <= f_right {
                filterbank[m][k] = Float((f_right - freq) / (f_right - f_center))
            }
        }
    }

    return filterbank
}

private func power_to_db(mel_spec: [[Float]], n_mels: Int, n_frames: Int) -> [[Float]] {
    let amin: Float = 1e-10
    let top_db: Float = 80.0
    var result = mel_spec
    var global_max: Float = -.infinity

    for m in 0..<n_mels {
        for t in 0..<n_frames {
            let db = 10.0 * log10(max(amin, mel_spec[m][t]))
            result[m][t] = db
            if db > global_max { global_max = db }
        }
    }

    let floor_val = global_max - top_db
    for m in 0..<n_mels {
        for t in 0..<n_frames {
            if result[m][t] < floor_val { result[m][t] = floor_val }
        }
    }

    return result
}
