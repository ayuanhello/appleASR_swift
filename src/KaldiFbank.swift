import Accelerate
import Foundation

// Kaldi-compatible fbank feature front end (80-dim) used by the acoustic
// model.  Wraps the C++ srfft/kaldi_fbank implementation and the Swift-side
// options; the feature layout matches the runtime exactly.
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// kaldi::Rand(NULL) in the runtime's EmbeddedAcousticRecognition resolves to
// libsystem_c's rand_r on the process-global RandomState (captured seed: the
// state consumed by the first frame is 42).  The state advances by two draws
// per dithered sample, 400 samples per frame, and is reset per utterance.
@inline(__always)
func kaldiRandState(_ state: inout UInt64) -> UInt64 {
    state = (16_807 * state) % 2_147_483_647
    return state
}

// kaldi::Dither: dither_value 1.0; Box-Muller in the exact float/double mix
// from the disassembly (double (r+1)/(2^31+1) -> float, logf/sqrtf, and
// float(double(u2)*2pi) -> cosf).
@inline(__always)
func kaldiDitherNoise(_ state: inout UInt64) -> Float {
    let r1 = Double(kaldiRandState(&state))
    let r2 = Double(kaldiRandState(&state))
    let u1 = Float((r1 + 1.0) / 2_147_483_649.0)
    let u2 = Float((r2 + 1.0) / 2_147_483_649.0)
    let magnitude = sqrtf(logf(u1) * -2.0)
    let angle = Float(Double(u2) * 6.283185307179586)
    return magnitude * cosf(angle)
}

// Bit-faithful port of Kaldi's frontend (matrix/srfft.cc,
// feat/feature-window.cc, feat/feature-fbank.cc, feat/mel-computations.cc)
// for the exact options the embedded dictation asset uses:
//   16 kHz, 25 ms povey window, 10 ms shift, dither 1.0, no DC-offset
//   removal option change, preemphasis 0.97, 80 mel bins, low 20 Hz,
//   high 8000 Hz, use_power, log fbank.
// All arithmetic is single precision in the same order as the C++ code so
// the produced log-mel frames match the runtime bit for bit.

// MARK: - split radix FFT (matrix/srfft.cc)

private final class SplitRadixComplexFft {
    let n: Int
    let logn: Int
    var brseed: [Int] = []
    var tab: [[Float]] = []

    init(n: Int) {
        self.n = n
        var logn = 0
        var value = n
        while value > 1 {
            value >>= 1
            logn += 1
        }
        self.logn = logn
        computeTables()
    }

    private func computeTables() {
        let pi2 = 2.0 * Double.pi
        var lg2 = logn >> 1
        if logn & 1 != 0 { lg2 += 1 }
        brseed = [Int](repeating: 0, count: 1 << lg2)
        brseed[0] = 0
        if brseed.count > 1 { brseed[1] = 1 }
        if lg2 >= 2 {
            for j in 2...lg2 {
                let imax = 1 << (j - 1)
                for i in 0..<imax {
                    brseed[i] <<= 1
                    brseed[i + imax] = brseed[i] + 1
                }
            }
        }
        if logn < 4 { return }
        tab = []
        for i in stride(from: logn, through: 4, by: -1) {
            let m = 1 << i
            let m2 = m / 2
            let m4 = m2 / 2
            let m8 = m4 / 2
            let nel = m4 - 2
            var entry = [Float](repeating: 0, count: 6 * nel)
            var cn = 0
            var spcn = nel
            var smcn = 2 * nel
            var c3n = 3 * nel
            var spc3n = 4 * nel
            var smc3n = 5 * nel
            for n in 1..<m4 {
                if n == m8 { continue }
                var ang = Float(Double(n) * pi2 / Double(m))
                var c = cosf(ang)
                var s = sinf(ang)
                entry[cn] = c
                entry[spcn] = -(s + c)
                entry[smcn] = s - c
                cn += 1; spcn += 1; smcn += 1
                ang = Float(3.0 * Double(n) * pi2 / Double(m))
                c = cosf(ang)
                s = sinf(ang)
                entry[c3n] = c
                entry[spc3n] = -(s + c)
                entry[smc3n] = s - c
                c3n += 1; spc3n += 1; smc3n += 1
            }
            tab.insert(entry, at: 0)
        }
    }

    func compute(_ x: UnsafeMutablePointer<Float>,
                 _ y: UnsafeMutablePointer<Float>) {
        computeRecursive(x, y, logn)
        if logn > 1 {
            bitReversePermute(x, logn)
            bitReversePermute(y, logn)
        }
    }

    private func bitReversePermute(_ x: UnsafeMutablePointer<Float>,
                                   _ logn: Int) {
        var lg2 = logn >> 1
        let n = 1 << lg2
        if logn & 1 != 0 { lg2 += 1 }
        var off = 1
        while off < n {
            let fj = n * brseed[off]
            let i = off
            var j = fj
            let tmp = x[i]
            x[i] = x[j]
            x[j] = tmp
            var xp = i
            var gno = 1
            while gno < brseed[off] {
                xp += n
                j = fj + brseed[gno]
                gno += 1
                let t = x[xp]
                x[xp] = x[j]
                x[j] = t
            }
            off += 1
            _ = lg2
        }
    }

    private func computeRecursive(_ xr: UnsafeMutablePointer<Float>,
                                  _ xi: UnsafeMutablePointer<Float>,
                                  _ logn: Int) {
        let sqhalf = Float(0.70710678118654752440)
        if logn < 3 {
            if logn == 2 {
                var xr2 = 2
                var xi2 = 2
                var tmp1 = xr[0] + xr[xr2]
                xr[xr2] = xr[0] - xr[xr2]
                xr[0] = tmp1
                tmp1 = xi[0] + xi[xi2]
                xi[xi2] = xi[0] - xi[xi2]
                xi[0] = tmp1
                xr2 += 1
                xi2 += 1
                tmp1 = xr[1] + xr[xr2]
                xr[xr2] = xr[1] - xr[xr2]
                xr[1] = tmp1
                tmp1 = xi[1] + xi[xi2]
                xi[xi2] = xi[1] - xi[xi2]
                xi[1] = tmp1
                xr2 = 1
                xi2 = 1
                tmp1 = xr[0] + xr[xr2]
                xr[xr2] = xr[0] - xr[xr2]
                xr[0] = tmp1
                tmp1 = xi[0] + xi[xi2]
                xi[xi2] = xi[0] - xi[xi2]
                xi[0] = tmp1
                let xr1 = 2
                let xi1 = 2
                xr2 = 3
                xi2 = 3
                tmp1 = xr[xr1] + xi[xi2]
                let tmp2 = xi[xi1] + xr[xr2]
                xi[xi1] = xi[xi1] - xr[xr2]
                xr[xr2] = xr[xr1] - xi[xi2]
                xr[xr1] = tmp1
                xi[xi2] = tmp2
                return
            } else if logn == 1 {
                let tmp1 = xr[0] + xr[1]
                xr[1] = xr[0] - xr[1]
                xr[0] = tmp1
                let tmp2 = xi[0] + xi[1]
                xi[1] = xi[0] - xi[1]
                xi[0] = tmp2
                return
            } else {
                return
            }
        }
        let m = 1 << logn
        let m2 = m / 2
        let m4 = m2 / 2
        let m8 = m4 / 2

        var xr1 = 0
        var xr2 = m2
        var xi1 = 0
        var xi2 = m2
        for _ in 0..<m2 {
            let tmp1 = xr[xr1] + xr[xr2]
            xr[xr2] = xr[xr1] - xr[xr2]
            xr2 += 1
            xr[xr1] = tmp1
            xr1 += 1
            let tmp2 = xi[xi1] + xi[xi2]
            xi[xi2] = xi[xi1] - xi[xi2]
            xi2 += 1
            xi[xi1] = tmp2
            xi1 += 1
        }

        xr1 = m2
        xr2 = xr1 + m4
        xi1 = m2
        xi2 = xi1 + m4
        for _ in 0..<m4 {
            let tmp1 = xr[xr1] + xi[xi2]
            let tmp2 = xi[xi1] + xr[xr2]
            xi[xi1] = xi[xi1] - xr[xr2]
            xi1 += 1
            xr[xr2] = xr[xr1] - xi[xi2]
            xr2 += 1
            xr[xr1] = tmp1
            xr1 += 1
            xi[xi2] = tmp2
            xi2 += 1
        }

        xr1 = m2
        xr2 = xr1 + m4
        xi1 = m2
        xi2 = xi1 + m4
        var cn = 0
        var spcn = 0
        var smcn = 0
        var c3n = 0
        var spc3n = 0
        var smc3n = 0
        let nel = m4 - 2
        if logn >= 4 {
            spcn = nel
            smcn = 2 * nel
            c3n = 3 * nel
            spc3n = 4 * nel
            smc3n = 5 * nel
        }
        xr1 += 1; xr2 += 1; xi1 += 1; xi2 += 1
        for n in 1..<m4 {
            if n == m8 {
                let tmp1 = sqhalf * (xr[xr1] + xi[xi1])
                xi[xi1] = sqhalf * (xi[xi1] - xr[xr1])
                xr[xr1] = tmp1
                let tmp2 = sqhalf * (xi[xi2] - xr[xr2])
                xi[xi2] = -sqhalf * (xr[xr2] + xi[xi2])
                xr[xr2] = tmp2
            } else {
                let entry = tab[logn - 4]
                let tmp2 = entry[cn] * (xr[xr1] + xi[xi1]); cn += 1
                let tmp1 = entry[spcn] * xr[xr1] + tmp2; spcn += 1
                xr[xr1] = entry[smcn] * xi[xi1] + tmp2; smcn += 1
                xi[xi1] = tmp1
                let tmp3 = entry[c3n] * (xr[xr2] + xi[xi2]); c3n += 1
                let tmp4 = entry[spc3n] * xr[xr2] + tmp3; spc3n += 1
                xr[xr2] = entry[smc3n] * xi[xi2] + tmp3; smc3n += 1
                xi[xi2] = tmp4
            }
            xr1 += 1; xr2 += 1; xi1 += 1; xi2 += 1
        }

        computeRecursive(xr, xi, logn - 1)
        computeRecursive(xr + m2, xi + m2, logn - 2)
        let m4b = 3 * (m / 4)
        computeRecursive(xr + m4b, xi + m4b, logn - 2)
    }
}

private final class SplitRadixRealFft {
    let n: Int
    let complex: SplitRadixComplexFft

    init(n: Int) {
        self.n = n
        complex = SplitRadixComplexFft(n: n / 2)
    }

    /// Forward real FFT on an interleaved buffer of `n` floats.
    func compute(_ data: UnsafeMutablePointer<Float>) {
        let n = self.n
        let n2 = n / 2
        var temp = [Float](repeating: 0, count: n2)
        for i in 0..<n2 {
            data[i] = data[i * 2]
            temp[i] = data[i * 2 + 1]
        }
        for i in 0..<n2 { data[n2 + i] = temp[i] }
        complex.compute(data, data + n2)
        for i in 0..<n2 { temp[i] = data[n2 + i] }
        var i = n2 - 1
        while i > 0 {
            data[i * 2] = data[i]
            data[i * 2 + 1] = temp[i]
            i -= 1
        }
        data[1] = temp[0]

        let rootAngle = Float(Double.pi * 2.0 / Double(n))
        let rootNRe = cosf(-rootAngle)
        let rootNIm = sinf(-rootAngle)
        var kNRe: Float = 1.0
        var kNIm: Float = 0.0
        var k = 1
        while 2 * k <= n2 {
            let tmpRe = rootNRe * kNRe - rootNIm * kNIm
            let tmpIm = rootNRe * kNIm + rootNIm * kNRe
            kNRe = tmpRe
            kNIm = tmpIm
            let ckRe = 0.5 * (data[2 * k] + data[n - 2 * k])
            let ckIm = 0.5 * (data[2 * k + 1] - data[n - 2 * k + 1])
            let dkRe = 0.5 * (data[2 * k + 1] + data[n - 2 * k + 1])
            let dkIm = -0.5 * (data[2 * k] - data[n - 2 * k])
            data[2 * k] = ckRe
            data[2 * k + 1] = ckIm
            data[2 * k] += dkRe * kNRe - dkIm * kNIm
            data[2 * k + 1] += dkRe * kNIm + dkIm * kNRe
            let kdash = n2 - k
            if kdash != k {
                data[2 * kdash] = ckRe
                data[2 * kdash + 1] = -ckIm
                data[2 * kdash] += dkRe * -kNRe - (-dkIm) * kNIm
                data[2 * kdash + 1] += dkRe * kNIm + (-dkIm) * -kNRe
            }
            k += 1
        }
        let zeroth = data[0] + data[1]
        let n2th = data[0] - data[1]
        data[0] = zeroth
        data[1] = n2th
    }
}

// MARK: - power spectrum

private func computePowerSpectrum(_ waveform: inout [Float]) {
    let dim = waveform.count
    let half = dim / 2
    let firstEnergy = waveform[0] * waveform[0]
    let lastEnergy = waveform[1] * waveform[1]
    for i in 1..<half {
        let real = waveform[2 * i]
        let imag = waveform[2 * i + 1]
        waveform[i] = real * real + imag * imag
    }
    waveform[0] = firstEnergy
    waveform[half] = lastEnergy
}

// MARK: - mel banks (feat/mel-computations.cc)

private struct MelBanks {
    struct Bin {
        var offset: Int
        var weights: [Float]
    }
    var bins: [Bin] = []

    static func melScale(_ frequency: Float) -> Float {
        1127.0 * 1.0 * logf(1.0 + frequency / 700.0)
    }

    init(numBins: Int, sampleFrequency: Float, paddedWindow: Int) {
        let numFftBins = paddedWindow / 2
        let nyquist = 0.5 * sampleFrequency
        let lowFrequency: Float = 20.0
        let highFrequency = nyquist
        let fftBinWidth = sampleFrequency / Float(paddedWindow)
        let melLow = MelBanks.melScale(lowFrequency)
        let melHigh = MelBanks.melScale(highFrequency)
        let delta = (melHigh - melLow) / Float(numBins + 1)
        for bin in 0..<numBins {
            let leftMel = melLow + Float(bin) * delta
            let centerMel = melLow + Float(bin + 1) * delta
            let rightMel = melLow + Float(bin + 2) * delta
            var thisBin = [Float](repeating: 0, count: numFftBins)
            var firstIndex = -1
            var lastIndex = -1
            for i in 0..<numFftBins {
                let freq = fftBinWidth * Float(i)
                let mel = MelBanks.melScale(freq)
                if mel > leftMel && mel < rightMel {
                    let weight: Float
                    if mel <= centerMel {
                        weight = (mel - leftMel) / (centerMel - leftMel)
                    } else {
                        weight = (rightMel - mel) / (rightMel - centerMel)
                    }
                    thisBin[i] = weight
                    if firstIndex == -1 { firstIndex = i }
                    lastIndex = i
                }
            }
            guard firstIndex >= 0, lastIndex >= firstIndex else {
                bins.append(Bin(offset: 0, weights: []))
                continue
            }
            let size = lastIndex + 1 - firstIndex
            bins.append(Bin(offset: firstIndex,
                            weights: Array(thisBin[firstIndex
                                ..< (firstIndex + size)])))
        }
    }

    func compute(_ power: [Float], into output: inout [Float]) {
        for (index, bin) in bins.enumerated() {
            var energy: Float = 0
            if !bin.weights.isEmpty {
                energy = cblas_sdot(Int32(bin.weights.count),
                                    bin.weights, 1,
                                    Array(power[bin.offset..<(bin.offset
                                        + bin.weights.count)]), 1)
            }
            output[index] = energy
        }
    }
}

// MARK: - frontend

struct KaldiFbankOptions {
    var sampleFrequency: Float = 16_000
    var windowSize = 400
    var paddedWindow = 512
    var shift = 160
    var preemphasis: Float = 0.97
    var dither: Float = 1.0
    var removeDCOffset = true
    var numBins = 80
    var energyFloor: Float = 1.1920929e-07  // numeric_limits<float>::epsilon()
}

final class KaldiFbank {
    let options: KaldiFbankOptions
    private let window: [Float]
    private let fft: SplitRadixRealFft
    private let melBanks: MelBanks
    private var randState: UInt64 = 42

    init(options: KaldiFbankOptions = KaldiFbankOptions()) {
        self.options = options
        let length = options.windowSize
        var values = [Float](repeating: 0, count: length)
        let a = 2.0 * Double.pi / Double(length - 1)
        for i in 0..<length {
            values[i] = Float(pow(0.5 - 0.5 * cos(a * Double(i)), 0.85))
        }
        window = values
        fft = SplitRadixRealFft(n: options.paddedWindow)
        melBanks = MelBanks(numBins: options.numBins,
                            sampleFrequency: options.sampleFrequency,
                            paddedWindow: options.paddedWindow)
    }

    func reset() { randState = 42 }

    /// Extracts and computes one frame starting at sample `start`.
    func frame(_ samples: [Int16], start: Int) -> [Float] {
        let length = options.windowSize
        var windowed = [Float](repeating: 0, count: options.paddedWindow)
        let synth = appleASRCachedEnvironment["KFB_SYNTH"] != nil
        for offset in 0..<length {
            if synth {
                windowed[offset] = Float(sin(0.1 * Double(offset)))
            } else {
                let source = min(max(start + offset, 0), samples.count - 1)
                windowed[offset] = Float(samples[source])
            }
        }
        if synth {
            for index in 0..<length { windowed[index] *= window[index] }
            if let path = appleASRCachedEnvironment["KFB_DUMP"] {
                let bits = windowed.map { $0.bitPattern.littleEndian }
                try? bits.withUnsafeBytes { Data($0) }
                    .write(to: URL(fileURLWithPath: path))
            }
            windowed.withUnsafeMutableBufferPointer { buffer in
                fft.compute(buffer.baseAddress!)
            }
            computePowerSpectrum(&windowed)
            if appleASRCachedEnvironment["KFB_POWER"] != nil {
                let bits = windowed.map { $0.bitPattern.littleEndian }
                try? bits.withUnsafeBytes { Data($0) }
                    .write(to: URL(fileURLWithPath: "/tmp/power-synth.f32"))
            }
            return [Float](repeating: 0, count: options.numBins)
        }
        if options.dither != 0.0 {
            for index in 0..<length {
                windowed[index] += options.dither
                    * kaldiDitherNoise(&randState)
            }
        }
        if options.removeDCOffset {
            // Kaldi's VectorBase::Sum() is a cblas_sdot with a stride-0
            // vector, not a sequential loop.
            var one: Float = 1
            let sum = windowed.withUnsafeMutableBufferPointer { buffer in
                cblas_sdot(Int32(length), buffer.baseAddress!, 1, &one, 0)
            }
            let correction = -sum / Float(length)
            for index in 0..<length { windowed[index] += correction }
        }
        var previous = windowed[0]
        for index in 1..<length {
            let current = windowed[index]
            windowed[index] -= options.preemphasis * previous
            previous = current
        }
        windowed[0] -= options.preemphasis * windowed[0]
        let rawEnergy: Float = {
            var energy: Float = 0
            for index in 0..<length { energy += windowed[index] * windowed[index] }
            return logf(max(energy, options.energyFloor))
        }()
        for index in 0..<length { windowed[index] *= window[index] }
        let framedEnergy = cblas_sdot(Int32(options.paddedWindow), windowed, 1,
                                      windowed, 1)
        if appleASRCachedEnvironment["KFB_DEBUG"] != nil {
            fputs("energy raw=\(rawEnergy) post=\(logf(max(framedEnergy, options.energyFloor)))\n", stderr)
        }
        if let path = appleASRCachedEnvironment["KFB_DUMP"] {
            let bits = windowed.map { $0.bitPattern.littleEndian }
            try? bits.withUnsafeBytes { Data($0) }
                .write(to: URL(fileURLWithPath: path))
        }
        windowed.withUnsafeMutableBufferPointer { buffer in
            fft.compute(buffer.baseAddress!)
        }
        computePowerSpectrum(&windowed)
        let half = options.paddedWindow / 2 + 1
        let power = Array(windowed[0..<half])
        if appleASRCachedEnvironment["KFB_POWER"] != nil {
            fputs("power[0..6]=\(power[0..<7])\n", stderr)
            let bin = melBanks.bins[0]
            fputs("bin0 offset=\(bin.offset) w=\(bin.weights.prefix(8))\n", stderr)
            let bin1 = melBanks.bins[1]
            fputs("bin1 offset=\(bin1.offset) w=\(bin1.weights.prefix(8))\n", stderr)
        }
        var mel = [Float](repeating: 0, count: options.numBins)
        melBanks.compute(power, into: &mel)
        for index in 0..<mel.count where mel[index] < options.energyFloor {
            mel[index] = options.energyFloor
        }
        for index in 0..<mel.count { mel[index] = logf(mel[index]) }
        return mel
    }
}
