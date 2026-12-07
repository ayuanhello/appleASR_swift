import Foundation

// Asset-driven FST engine for the zh_CN offline dictation port.
// Parses Apple's squeezed/quantized OpenFst assets (QuantizedFST) and hosts the
// TLG first-pass beam-search decoder (TLGDecoder), the acoustic/transition map
// (TransitionAcousticMap) and the lexical word resolver.  All rules, tables and
// weights come from the parsed asset; this file only decodes them faithfully
// (Kaldi/Quasar OnlineLatticeBiglmFasterDecoder semantics).
//
// ProcessInfo.environment rebuilds and searches environ on every access;
// reading it per hot-path call dominated decode time.  Cache it once.
private let appleASRCachedEnvironment: [String: String] =
    ProcessInfo.processInfo.environment

// Foundation's JSON writer rejects non-finite floats; only the diagnostics
// carry them (a composed-LM final weight may be +inf).  Saturate for output.
func jsonFloat(_ value: Float) -> Double {
    if value.isFinite { return Double(value) }
    return value.sign == .minus ? -1e30 : 1e30
}

enum FSTError: Error, CustomStringConvertible {
    case invalid(String)

    var description: String {
        switch self {
        case .invalid(let message):
            return "FST: \(message)"
        }
    }
}

struct QuantizedFSTLayout {
    let fstType: String
    let startState: Int
    let numStates: Int
    let numArcs: Int
    let stateOffset: Int
    let stateCount: Int
    let arcOffset: Int
    let recordSize: Int
    let finalOffset: Int
    let weightScale: Float
    let weightRate: Float
    let weightBits: Int
    let weightMask: UInt64
    let isAcceptor: Bool
}

private let quantizedFSTAlignment = 16

private func alignedOffset(_ offset: Int) -> Int {
    (offset + quantizedFSTAlignment - 1) & ~(quantizedFSTAlignment - 1)
}

private func readUnaligned<T>(_ data: Data, _ offset: Int, _ type: T.Type) -> T {
    data.withUnsafeBytes {
        $0.loadUnaligned(fromByteOffset: offset, as: T.self)
    }
}

private func readOpenFstString(_ data: Data, _ offset: Int) throws -> (String, Int) {
    let length = Int(readUnaligned(data, offset, Int32.self))
    guard length >= 0, offset + 4 + length <= data.count else {
        throw FSTError.invalid("invalid OpenFst string at \(offset)")
    }
    let start = offset + 4
    let value = String(
        data: data.subdata(in: start..<(start + length)),
        encoding: .ascii
    ) ?? ""
    return (value, start + length)
}

func readQuantizedFSTLayout(_ data: Data) throws -> QuantizedFSTLayout {
    guard data.count >= 96,
          UInt32(littleEndian: readUnaligned(data, 0, UInt32.self))
            == 0x7EB2_FDD6 else {
        throw FSTError.invalid("not a squeezed OpenFst file")
    }
    let typeResult = try readOpenFstString(data, 4)
    guard typeResult.0.hasPrefix("squeezed_quantized_") else {
        throw FSTError.invalid("unsupported type \(typeResult.0)")
    }
    let arcTypeResult = try readOpenFstString(data, typeResult.1)
    _ = arcTypeResult.0
    var offset = arcTypeResult.1
    let version = Int(readUnaligned(data, offset, Int32.self))
    let flags = Int(readUnaligned(data, offset + 4, Int32.self))
    offset += 8
    guard version == 3, flags == 4 else {
        throw FSTError.invalid("header version \(version), flags \(flags)")
    }
    let startState = Int(readUnaligned(data, offset + 8, Int64.self))
    let numStates = Int(readUnaligned(data, offset + 16, Int64.self))
    let numArcs = Int(readUnaligned(data, offset + 24, Int64.self))
    offset += 32
    let squeezedHeader = offset - 8
    let repeatedArcs = Int(
        UInt32(littleEndian: readUnaligned(data, squeezedHeader, UInt32.self))
    )
    let weightScale = Float(
        bitPattern: UInt32(littleEndian: readUnaligned(
            data,
            squeezedHeader + 8,
            UInt32.self
        ))
    )
    let weightRate = Float(
        bitPattern: UInt32(littleEndian: readUnaligned(
            data,
            squeezedHeader + 12,
            UInt32.self
        ))
    )
    let weightBits = Int(Int32(
        littleEndian: readUnaligned(
            data,
            squeezedHeader + 16,
            Int32.self
        )
    ))
    let weightMaskStored = UInt64(littleEndian: readUnaligned(
        data,
        squeezedHeader + 24,
        UInt64.self
    ))
    // The squeezed acceptor variant stores the mask as a uint32 at +20
    // instead of a uint64 at +24 (verified against ngasr_enum/datapatch bigG).
    let weightMaskAcceptor = UInt64(
        UInt32(littleEndian: readUnaligned(
            data,
            squeezedHeader + 20,
            UInt32.self
        ))
    )
    let weightMask = weightMaskStored != 0
        ? weightMaskStored
        : weightMaskAcceptor
    guard repeatedArcs == numArcs else {
        throw FSTError.invalid("arc count mismatch")
    }
    guard weightScale.isFinite, weightScale > 0 else {
        throw FSTError.invalid("invalid weight scale")
    }
    guard numStates > 0, numArcs > 0,
           startState >= 0, startState < numStates else {
        throw FSTError.invalid("invalid state or arc count")
    }
    let isAcceptor = typeResult.0.contains("acceptor")
    let recordSize = isAcceptor ? 8 : 12

    // SqueezedFstImpl::Read reads a 24-byte quantization-options block,
    // then maps numStates int32 entries and numArcs arc records.  Both
    // regions are preceded by AlignInput(stream); its on-disk alignment is
    // 16 bytes.  Read the layout directly instead of scanning for a
    // plausible monotonic table.
    let stateOffset = alignedOffset(offset + 24)
    let arcOffset = alignedOffset(stateOffset + numStates * 4)
    let finalOffset = alignedOffset(arcOffset + numArcs * recordSize)
    // SqueezedFstImpl::Read maps this region into impl+0x60.  ArcIterator
    // and Final address the mapped bytes through impl+0x68 (the data field
    // of MappedFile).  Negative state entries are 1-based indices into the
    // shared records; zero therefore addresses the first record.
    let sharedOffset = finalOffset
    guard stateOffset + numStates * 4 <= data.count,
          sharedOffset <= data.count,
          (data.count - finalOffset) % 8 == 0 else {
        throw FSTError.invalid("truncated squeezed state, arc, or alias table")
    }

    // Reinit() decodes each state-table word as follows:
    //   word > 0:  arc start = word - 1
    //   word <= 0: shared record at alias[-word], whose second int32 is a
    //              one-based arc start
    // A non-positive word also carries a final weight in that shared
    // record; positive words are non-final.
    for state in 0..<numStates {
        let word = Int(readUnaligned(
            data,
            stateOffset + state * 4,
            Int32.self
        ))
        let start: Int
        if word > 0 {
            start = word - 1
        } else {
            let aliasOffset = sharedOffset + abs(word) * 8
            guard aliasOffset + 8 <= data.count else {
                throw FSTError.invalid("state \(state) alias is out of range")
            }
            start = Int(readUnaligned(
                data,
                aliasOffset + 4,
                Int32.self
            )) - 1
        }
        guard start >= 0, start < numArcs else {
            throw FSTError.invalid("state \(state) arc start is invalid")
        }
        if word <= 0 {
            let aliasOffset = sharedOffset + abs(word) * 8
            let finalWeight = readUnaligned(data, aliasOffset, Float.self)
            guard finalWeight.isFinite || finalWeight == .infinity else {
                throw FSTError.invalid("state \(state) final weight is invalid")
            }
        }
    }
    return QuantizedFSTLayout(
        fstType: typeResult.0,
        startState: startState,
        numStates: numStates,
        numArcs: numArcs,
        stateOffset: stateOffset,
        stateCount: numStates,
        arcOffset: arcOffset,
        recordSize: recordSize,
        finalOffset: finalOffset,
        weightScale: weightScale,
        weightRate: weightRate,
        weightBits: weightBits,
        weightMask: weightMask,
        isAcceptor: isAcceptor
    )
}

struct FSTArc {
    let destination: Int
    let inputLabel: Int
    let outputLabel: Int
    let weight: Float
}

func readTransitionUnits(asset: URL) throws -> [Int?] {
    let text = try String(
        contentsOf: asset.appendingPathComponent("AM-Conformer/final.mdl"),
        encoding: .utf8
    )
    guard let opening = text.range(of: "<Triples>"),
          let closing = text.range(
              of: "</Triples>",
              range: opening.upperBound..<text.endIndex
          ) else {
        throw FSTError.invalid("missing <Triples> in final.mdl")
    }
    var pairs: [(Int, Int)] = []
    for line in text[opening.upperBound..<closing.lowerBound]
        .split(whereSeparator: \.isNewline) {
        let fields = line.split(whereSeparator: \.isWhitespace)
        guard fields.count == 3,
              let transition = Int(fields[0]),
              let unit = Int(fields[2]) else {
            continue
        }
        pairs.append((transition, unit))
    }
    guard let maximum = pairs.map(\.0).max(), !pairs.isEmpty else {
        throw FSTError.invalid("empty transition triples")
    }
    var result = [Int?](
        repeating: nil,
        count: max(16384, maximum + 1)
    )
    for (transition, unit) in pairs { result[transition] = unit }
    return result
}

final class TransitionAcousticMap {
    let unitLogits: [[Float]]
    let transitionLabels: [Int]
    let unitLabels: [Int]
    private let blankUnit = 0
    private let blankLabel = 1
    private let silenceLabels = [10, 11]
    private let labelToUnit: [Int?]
    // Exact ilabel -> pdf table captured from the simulator's
    // OnlineDecodableMatrixScaledMapped (map pointer at [this+8]->+0x60).
    private let labelToPdf: [Int32]?
    // matrix-scaled-mapped ilabel-score-file (internal LM subtraction):
    // offset[label] added to the raw unit score BEFORE the -12 clip and the
    // 2.0 scale (disassembly 0x688b40: value = score[map[label]]; optional
    // + offset[label] when flag [this+0x1c]==1).  Empty for zh_CN (flag 0).
    private let ilabelOffsets: [Float]
    private let oracleScores: [[Float]]?
    private let amScaleQuery: Float = {
        Float(appleASRCachedEnvironment["APPLE_ASR_AM_SCALE"] ?? "")
            ?? 2.0
    }()
    private let decodeThreshold: Float
    private let transitionPeriod: Int
    private let labelsByUnit: [Int: [Int]]

    /// Segment view (§3.13): the same tables over a row subset of an
    /// already-normalized map.  The runtime's per-segment decoder consumes
    /// the decodable rows [cursor, end) of the shared acoustic stream.
    init(sharing template: TransitionAcousticMap, rows: ArraySlice<[Float]>) {
        unitLogits = Array(rows)
        transitionLabels = template.transitionLabels
        unitLabels = template.unitLabels
        labelToUnit = template.labelToUnit
        labelToPdf = template.labelToPdf
        ilabelOffsets = template.ilabelOffsets
        oracleScores = template.oracleScores
        decodeThreshold = template.decodeThreshold
        transitionPeriod = template.transitionPeriod
        labelsByUnit = template.labelsByUnit
    }

    init(
        unitLogits: [[Float]],
        transitionUnits: [Int?],
        graphLabels: Set<Int>,
        amScale: Float = 1,
        labelToPdfMap: URL? = nil,
        ilabelOffsets: [Float] = [],
        oracleScores: [[Float]]? = nil
    ) {        // The AM graph emits the runtime's log-posterior matrix directly
        // (BNNS/MIL/CoreML all execute the same asset graph; the local BNNS
        // output is bit-identical to the runtime's captured execute buffers,
        // verified chunk-by-chunk on 2094).  The runtime's
        // OnlineDecodableMatrixScaledMapped consumes those rows unchanged
        // (only the per-label offset, -12 threshold and 2.0 scale), so no
        // re-normalization may be applied: a log-softmax over 6000 terms
        // shifts every row by the float log(Σexp) residual (~1e-5), which
        // accumulates into the observed per-word decoder-cost drift.  The
        // APPLE_ASR_AM_LOGSOFTMAX switch restores the old normalization.
        let scaled: [[Float]]
        if appleASRCachedEnvironment["APPLE_ASR_AM_LOGSOFTMAX"] != nil {
            scaled = unitLogits.map { row -> [Float] in
                guard let maximum = row.max() else { return row }
                var sum: Float = 0
                for value in row { sum += exp(value - maximum) }
                let logSumExp = maximum + log(max(1e-30, sum))
                return row.map { ($0 - logSumExp) * amScale }
            }
        } else {
            scaled = unitLogits
        }
        self.unitLogits = scaled
        var table: [Int32]? = nil
        if let url = labelToPdfMap,
           let data = try? Data(contentsOf: url), !data.isEmpty {
            table = data.withUnsafeBytes { buffer in
                Array(buffer.bindMemory(to: Int32.self))
            }
        }
        labelToPdf = table
        self.ilabelOffsets = ilabelOffsets
        self.oracleScores = oracleScores
        // The BNNS/MIL AM output is already the runtime's log-posterior
        // matrix (verified equal to the captured decodable scores), so the
        // log-softmax below is only a guard for raw-logit backends and
        // amScale must stay 1: the -12 clip and 2.0 scale are applied at
        // query time exactly like OnlineDecodableMatrixScaledMapped.
        decodeThreshold = 12.0
        guard let maximumTransition = transitionUnits.indices.reversed().first(
            where: { transitionUnits[$0] != nil }
        ) else {
            fatalError("transition model has no PDFs")
        }
        // TLG phone-loop arcs encode the transition ID in the low field:
        // label = phone_loop_position * (max_transition + 1) + transition.
        // Apple's checker graph uses the same encoding (Gneg shares the
        // resulting 36-bit label namespace), so decoding the low field is
        // required before looking up the transition model.
        transitionPeriod = maximumTransition + 1
        var mapping = [Int?](repeating: nil, count: 16_384)
        for (transition, unit) in transitionUnits.enumerated() {
            guard transition < mapping.count else { continue }
            mapping[transition] = unit
        }
        labelToUnit = mapping
        var grouped: [Int: [Int]] = [:]
        let acousticUnits: [Int?] = mapping
        let period = transitionPeriod
        for label in graphLabels {
            guard label > 0 else { continue }
            let transition = label % period
            guard transition >= 0, transition < acousticUnits.count,
                  let unit = acousticUnits[transition], !scaled.isEmpty,
                  unit >= 0, unit < scaled[0].count else {
                continue
            }
            grouped[unit, default: []].append(label)
        }
        labelsByUnit = grouped
        unitLabels = grouped.keys.sorted()
        var labels: [Int] = []
        labels.reserveCapacity(transitionUnits.count + silenceLabels.count)
        for (transition, unitValue) in transitionUnits.enumerated() {
            guard let unit = unitValue,
                  transition < mapping.count,
                  unit >= 0,
                  !scaled.isEmpty,
                  unit < scaled[0].count else { continue }
            labels.append(transition)
        }
        labels.append(contentsOf: silenceLabels)
        transitionLabels = Array(Set(labels)).sorted()
    }

    private var acDebugPrinted = 0
    // Captured runtime acoustic costs (ProcessEmitting, 0x3f2870) never
    // exceed 24 = 2 x 12: the decodable clamps raw log-posteriors at -12 and
    // scales by 2 (blank cost ~0.00013).  APPLE_ASR_AC_PRUNE restores the
    // earlier pruning sentinel for comparison.
    private let acLabelWanted: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_AC_LABEL"
    ].flatMap { Int($0) }
    // Faithful runtime behaviour is "clip at -12, else -inf" (verified by
    // frontier counts).  APPLE_ASR_AC_CLAMP restores the old clamp-to-24
    // form for comparison.
    private let acClamp = appleASRCachedEnvironment[
        "APPLE_ASR_AC_CLAMP"
    ] != nil
    // APPLE_ASR_AC_DUMP=1: log every (frame, label, raw score) the decoder
    // queries, for offline comparison against captured expand/ac costs.
    private let acDump = appleASRCachedEnvironment[
        "APPLE_ASR_AC_DUMP"
    ] != nil
    // APPLE_ASR_AC_ORACLE=<tsv>: per-(frame,label) acoustic costs captured
    // from the simulator ("frame<TAB>label<TAB>cost"); overrides our AM for
    // those pairs (AM fidelity isolation experiment).
    private let acOracle: [Int64: Float]? = {
        guard let path = appleASRCachedEnvironment[
            "APPLE_ASR_AC_ORACLE"
        ] else { return nil }
        guard let text = try? String(contentsOfFile: path,
                                     encoding: .utf8) else { return nil }
        var map: [Int64: Float] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let parts = line.split(whereSeparator: { $0 == "\t" })
            guard parts.count >= 3, let f = Int(parts[0]),
                  let l = Int(parts[1]), let c = Float(parts[2]) else {
                continue
            }
            map[(Int64(f) << 32) | Int64(UInt32(truncatingIfNeeded: l))] = c
        }
        return map
    }()

    func topLabels(frame: Int, count: Int) -> [Int] {
        guard frame >= 0, frame < unitLogits.count else { return [] }
        let row = unitLogits[frame]
        var units: [(Float, Int)] = []
        units.reserveCapacity(count)
        for unit in unitLabels where unit > 0 {
            let value = row[unit]
            if units.count < count {
                units.append((value, unit))
                units.sort { $0.0 > $1.0 }
            } else if value > units[count - 1].0 {
                units[count - 1] = (value, unit)
                units.sort { $0.0 > $1.0 }
            }
        }
        var result = Set<Int>(silenceLabels)
        for (_, unit) in units {
            if unit == blankUnit {
                result.insert(blankLabel)
            } else if let labels = labelsByUnit[unit] {
                result.formUnion(labels)
            }
        }
        return result.sorted()
    }

    func logProbability(frame: Int, label: Int) -> Float {
        if let oracle = acOracle {
            let key = (Int64(frame) << 32)
                | Int64(UInt32(truncatingIfNeeded: label))
            if let cost = oracle[key] { return -cost }
        }
        if let oracle = oracleScores {
            guard frame >= 0, frame < oracle.count,
                  let pdf = unitForLabel(label),
                  pdf < oracle[frame].count else { return -1_000 }
            // Captured decodable scores are the raw per-pdf scores; the EN
            // internal-LM ilabel offset must be applied here too (same as
            // the default path) or the oracle-AM experiment is confounded.
            var raw = oracle[frame][pdf]
            if label >= 0, label < ilabelOffsets.count {
                raw += ilabelOffsets[label]
            }
            if !acClamp, raw <= -12.0 { return -1_000 }
            return acClamp ? max(raw, -12.0) * amScaleQuery
                : raw * amScaleQuery
        }
        guard frame >= 0, frame < unitLogits.count else { return -1_000 }
        let row = unitLogits[frame]
        var raw: Float
        if label == blankLabel {
            raw = row[blankUnit]
        } else if let unit = unitForLabel(label), unit < row.count {
            raw = row[unit]
        } else {
            return -1_000
        }
        // ilabel offsets (en_US internal LM subtraction) apply to the raw
        // score before the threshold/scale, blank label included (its
        // labels 1/2 carry the -0.5 entries in ilabel_scores.txt).
        if label >= 0, label < ilabelOffsets.count {
            raw += ilabelOffsets[label]
        }
        if let wanted = acLabelWanted, label == wanted {
            fputs("aclabel frame=\(frame) label=\(label) raw=\(raw) "
                + "cost=\(raw * amScaleQuery)\n", stderr)
        }
        if acDump {
            fputs("ACD \(frame) \(label) \(raw) \(raw * amScaleQuery)\n",
                  stderr)
        }
        if labelToPdf != nil {
            // OnlineDecodableMatrixScaledMapped (disassembly 0x688b40):
            // if raw <= -[this+0x20] (=12.0) the score is -inf (the label is
            // dropped), else raw * [this+0x18] (=2.0).  Verified by frontier
            // counts: only this form reproduces the runtime's 24-token
            // silence frames under the faithful ProcessEmitting gate.
            // APPLE_ASR_AC_CLAMP restores the old max(raw,-12) clamp.
            if !acClamp, raw <= -12.0 { return -1_000 }
            return acClamp ? max(raw, -12.0) * amScaleQuery
                : raw * amScaleQuery
        }
        return raw
    }

    func unitForLabel(_ label: Int) -> Int? {
        guard label > 0 else { return nil }
        if let table = labelToPdf {
            guard label < table.count else { return nil }
            let pdf = Int(table[label])
            return pdf >= 0 ? pdf : nil
        }
        let transition = label % transitionPeriod
        guard transition >= 0, transition < labelToUnit.count else {
            return nil
        }
        return labelToUnit[transition]
    }

    // Eager per-frame cost row over the labelToPdf label space: each entry
    // applies logProbability(frame:label:)'s default (no-oracle, no-dump)
    // expression exactly — raw = row[pdf] (row[blankUnit] for the blank
    // label), -1_000 when raw <= -12, else raw * amScaleQuery.  The
    // emission hot path then reads a let-captured array instead of the
    // memo bookkeeping closure.
    var eagerCostRowEnabled: Bool {
        acOracle == nil && oracleScores == nil && !acDump
            && acLabelWanted == nil && !acClamp && labelToPdf != nil
    }

    func costRow(frame: Int) -> [Float]? {
        guard eagerCostRowsCached, frame >= 0, frame < unitLogits.count,
              let table = labelToPdf else { return nil }
        let row = unitLogits[frame]
        let scale = amScaleQuery
        // emissionCost = -logProbability: kept labels get -(raw * scale),
        // dropped labels (no pdf / raw <= -12) get the +1_000 penalty
        // sentinel (= -(-1_000)).
        var costs = [Float](repeating: 1_000, count: table.count)
        let offsets = ilabelOffsets
        for label in table.indices {
            let unit: Int
            if label == blankLabel {
                unit = blankUnit
            } else {
                let pdf = Int(table[label])
                guard pdf >= 0 else { continue }
                unit = pdf
            }
            guard unit < row.count else { continue }
            var raw = row[unit]
            if label < offsets.count { raw += offsets[label] }
            if raw <= -12.0 { continue }
            costs[label] = -(raw * scale)
        }
        return costs
    }
    private lazy var eagerCostRowsCached: Bool = eagerCostRowEnabled

}

final class QuantizedFST {
    let layout: QuantizedFSTLayout
    private let boundaries: [Int]
    private let rawRecords: [UInt32]
    let finals: [Int: Float]
    private var arcCache: [Int: [FSTArc]] = [:]
    private var epsilonArcCache: [Int: [FSTArc]] = [:]
    private var stateLabelCache: [UInt64: [Int]] = [:]
    private var labelIndexCache: [Int: [Int: [Int]]] = [:]
    private var backoffArcCache: [Int: FSTArc] = [:]
    private var backoffNilStates: Set<Int> = []
    private let deterministicCacheSize = 100_000
    private var deterministicStateCache = [Int](
        repeating: -1,
        count: 100_000
    )
    private var deterministicLabelCache = [Int](
        repeating: -1,
        count: 100_000
    )
    private var deterministicValueCache = [FSTArc?](
        repeating: nil,
        count: 100_000
    )

    init(url: URL) throws {
        let data = try Data(contentsOf: url, options: [.mappedIfSafe])
        layout = try readQuantizedFSTLayout(data)
        var offsets: [Int] = []
        offsets.reserveCapacity(layout.numStates)
        for index in 0..<layout.stateCount {
            let word = Int(readUnaligned(
                data,
                layout.stateOffset + index * 4,
                Int32.self
            ))
            let start: Int
            if word > 0 {
                start = word - 1
            } else {
                let alias = layout.finalOffset + abs(word) * 8
                start = Int(readUnaligned(data, alias + 4, Int32.self)) - 1
            }
            offsets.append(start)
        }
        boundaries = offsets
        let parsedLayout = layout
        let count = parsedLayout.numArcs * (parsedLayout.recordSize / 4)
        rawRecords = data.withUnsafeBytes { buffer in
            let pointer = buffer.baseAddress!.advanced(
                by: parsedLayout.arcOffset
            ).assumingMemoryBound(to: UInt32.self)
            return Array(
                UnsafeBufferPointer(start: pointer, count: count)
            )
        }
        var finalValues: [Int: Float] = [:]
        for state in 0..<layout.numStates {
            let word = Int(readUnaligned(
                data,
                layout.stateOffset + state * 4,
                Int32.self
            ))
            guard word <= 0 else { continue }
            let alias = layout.finalOffset + abs(word) * 8
            let weight = readUnaligned(data, alias, Float.self)
            if weight.isFinite {
                finalValues[state] = weight
            }
        }
        finals = finalValues
    }

    func arcs(state: Int) -> [FSTArc] {
        if let cached = arcCache[state] { return cached }
        guard state >= 0, state < boundaries.count else { return [] }
        let left = boundaries[state]
        let right = state + 1 < boundaries.count
            ? boundaries[state + 1]
            : layout.numArcs
        guard left >= 0, right >= left, right <= layout.numArcs else {
            return []
        }
        let fields = layout.recordSize / 4
        var result: [FSTArc] = []
        result.reserveCapacity(right - left)
        for index in left..<right {
            let base = index * fields
            let first = rawRecords[base]
            let second = rawRecords[base + 1]
            let destination: Int
            let output: Int
            let input: Int
            var weightSign: UInt64 = 0
            if layout.isAcceptor {
                destination = Int(second)
                output = Int(
                    UInt64(first) >> UInt64(layout.weightBits + 1)
                )
                input = output
            } else {
                // SqueezedFstImpl<quantized transducer>::SetFullArc packs:
                //   bit 0            weight sign
                //   bits 1..12       quantized weight magnitude
                //   bits 13..37      olabel (LM word/class label)
                //   bits 38..63      ilabel (transition id)
                // Bytes 8..11 are the next state.  Verified against the
                // runtime ArcTpl returned by GetArcs (e.g. ilabel=1 blank arc,
                // olabel=16933 word arcs).
                guard rawRecords.count > base + 2 else {
                    return []
                }
                let packedLow = UInt64(rawRecords[base])
                let packedHigh = UInt64(rawRecords[base + 1])
                let packedWord = packedLow | (packedHigh << 32)
                let labelShift = UInt64(layout.weightBits + 1)
                let labelBits = UInt64((63 - layout.weightBits) / 2)
                let labelMask = (UInt64(1) << labelBits) - 1
                let outputShift = labelShift
                let inputShift = labelShift + labelBits
                destination = Int(rawRecords[base + 2])
                output = Int((packedWord >> outputShift) & labelMask)
                input = Int((packedWord >> inputShift) & labelMask)
                weightSign = packedWord & 1
            }
            let code: UInt32
            let weight: Float
            if layout.isAcceptor {
                let word = UInt64(first)
                code = UInt32(
                    truncatingIfNeeded: word & layout.weightMask
                ) >> 1
                let magnitude = Float(code) * layout.weightRate
                // BackoffDeterministicOnDemandFst returns negative
                // log-probabilities for the bigG acceptor arcs (captured
                // runtime weights are negative, e.g. -9.043 for label 16933).
                // The quantized acceptor sign bit is inverted relative to the
                // transducer encoding.
                weight = (word & 1) == 0 ? magnitude : -magnitude
            } else {
                code = UInt32(
                    truncatingIfNeeded:
                        (UInt64(rawRecords[base])
                            | (UInt64(rawRecords[base + 1]) << 32))
                        & layout.weightMask
                ) >> 1
                let magnitude = Float(code) * layout.weightRate
                weight = weightSign == 0 ? magnitude : -magnitude
            }
            result.append(
                FSTArc(
                    destination: destination,
                    inputLabel: input,
                    outputLabel: output,
                    weight: weight
                )
            )
        }
        if arcCache.count > 131_072 { arcCache.removeAll(keepingCapacity: true) }
        arcCache[state] = result
        return result
    }

    func arcs(state: Int, label: Int) -> [FSTArc] {
        if label == 0, let cached = epsilonArcCache[state] {
            return cached
        }
        let key = UInt64(state) << 32 | UInt64(label)
        let index: [Int: [Int]]
        if let cached = labelIndexCache[state] {
            index = cached
        } else {
            let all = arcs(state: state)
            var built: [Int: [Int]] = [:]
            for (i, arc) in all.enumerated() {
                built[arc.inputLabel, default: []].append(i)
            }
            labelIndexCache[state] = built
            index = built
        }
        let indices = index[label] ?? []
        stateLabelCache[key] = indices
        let all = arcs(state: state)
        let result = indices.map { all[$0] }
        if label == 0 {
            epsilonArcCache[state] = result
        }
        return result
    }

    private func backoffArc(state: Int) -> FSTArc? {
        if let cached = backoffArcCache[state] { return cached }
        if backoffNilStates.contains(state) { return nil }
        let candidates = arcs(state: state).filter {
            $0.inputLabel == 0
                && $0.outputLabel == 0
                && $0.destination != state
        }
        if let best = candidates.min(by: { $0.weight < $1.weight }) {
            backoffArcCache[state] = best
            return best
        }
        backoffNilStates.insert(state)
        return nil
    }

    // BackoffDeterministicOnDemandFst::GetArc first looks for a label arc
    // at the requested state.  On failure it follows an epsilon arc to the
    // backoff state, adds the backoff weight, and repeats recursively.
    // This is a weighted epsilon closure, not a search for an arbitrary
    // language model path.  Keep the lowest-cost successful result.
    func deterministicArc(state: Int, label: Int) -> FSTArc? {
        guard label != 0, state >= 0, state < layout.numStates else {
            return nil
        }
        let cacheKey = (state * 26_597 + label * 50_329)
            % deterministicCacheSize
        if deterministicStateCache[cacheKey] == state,
           deterministicLabelCache[cacheKey] == label {
            return deterministicValueCache[cacheKey]
        }
        var answer = arcs(state: state, label: label)
            .min(by: { $0.weight < $1.weight })
        if answer == nil {
            // GetBackoffState() accepts only a true phi arc: input label 0
            // and output label 0.  States can contain thousands of label-0
            // arcs with word outputs; those are not backoff arcs.
            if let backoff = backoffArc(state: state),
               let inherited = deterministicArc(
                   state: backoff.destination,
                   label: label
               ) {
                answer = FSTArc(
                    destination: inherited.destination,
                    inputLabel: inherited.inputLabel,
                    outputLabel: inherited.outputLabel,
                    weight: inherited.weight + backoff.weight
                )
            }
        }
        if let answer {
            deterministicStateCache[cacheKey] = state
            deterministicLabelCache[cacheKey] = label
            deterministicValueCache[cacheKey] = answer
        }
        return answer
    }

    func inputLabels() -> Set<Int> {
        let fields = layout.recordSize / 4
        var result = Set<Int>()
        result.reserveCapacity(16_384)
        for index in 0..<layout.numArcs {
            let base = index * fields
            if layout.isAcceptor {
                result.insert(Int(
                    UInt64(rawRecords[base])
                        >> UInt64(layout.weightBits + 1)
                ))
            } else {
                let packedWord =
                    UInt64(rawRecords[base])
                    | (UInt64(rawRecords[base + 1]) << 32)
                let labelShift = layout.weightBits + 1
                let labelBits = (63 - layout.weightBits) / 2
                let labelMask = (UInt64(1) << labelBits) - 1
                // Transducer: olabel at bit 13, ilabel at bit 13+labelBits.
                result.insert(Int(
                    (packedWord >> (labelShift + labelBits)) & labelMask
                ))
            }
        }
        return result
    }
}

struct TLGCandidate {
    let text: String
    let tokens: [String]
    let outputSymbols: [Int]
    let lmWords: [Int]
    let labels: [Int]
    let cost: Float
    let acousticCost: Float
    let graphCost: Float
    let lmCost: Float
    let finalState: Int
}

private final class HistoryNode {
    let previous: HistoryNode?
    let label: Int
    let output: Int?
    let count: Int

    init(
        previous: HistoryNode?,
        label: Int,
        output: Int?
    ) {
        self.previous = previous
        self.label = label
        self.output = output
        self.count = (previous?.count ?? 0) + 1
    }
}

private struct LMState: Hashable {
    // The runtime's RecurrentNeuralDeterministicFst allocates a distinct
    // state per word history (its LeftContext wrapper keeps the history even
    // though scoring only sees the last rnnlm-max-context-size words):
    // captured 0010 transitions show states 85 and 131 created from
    // histories that agree only in their last three words.  The state
    // identity therefore keeps a longer history; contextWords still returns
    // the last three entries for scoring.
    static let historyCap: Int = {
        // Captured 0010 RNN transitions identify the state identity as the
        // last 4 words: cap 4 reproduces 452 captured (state,label,next)
        // transitions, cap 5/9 only 430 (longer caps over-distinguish
        // histories the runtime merges).
        Int(appleASRCachedEnvironment[
            "APPLE_ASR_LM_STATE_CAP"
        ] ?? "") ?? 4
    }()
    let history: [Int]

    var lm1: Int { history.count > 0 ? history[history.count - 1] : 0 }
    var lm2: Int { history.count > 1 ? history[history.count - 2] : 0 }
    var lm3: Int { history.count > 2 ? history[history.count - 3] : 0 }

    func appending(_ word: Int) -> LMState {
        var next = history
        next.append(word)
        if next.count > Self.historyCap {
            next.removeFirst(next.count - Self.historyCap)
        }
        return LMState(history: next)
    }
}

private struct LMGraphState: Hashable {
    let first: Int
    let second: Int
}

private struct LMAdvance {
    let graphState: LMGraphState
    let lmState: LMState
    let cost: Float
    // Gneg (BackoffDeterministicOnDemandFst) component of `cost`.  The
    // simulator's stored lattice keeps FST+Gneg and the rescoring stage
    // replaces only the neural LM term, so rescoring needs this part
    // separately from the RNN score.
    var gnegCost: Float = 0
}

private struct SearchHypothesis {
    let state: Int
    let cost: Float
    let searchCost: Float
    let acousticCost: Float
    let graphCost: Float
    let lmCost: Float
    let history: HistoryNode?
    let lmMark: HistoryNode?
    let lmState: LMState
    let lmGraphState: LMGraphState
    let lmPendingText: String
    let lastLabel: Int
    let statePath: [Int]

    var key: SearchKey { SearchKey(hypothesis: self) }

    func replacingSearchState(
        state: Int,
        cost: Float,
        searchCost: Float,
        acousticCost: Float,
        graphCost: Float,
        lmCost: Float
    ) -> SearchHypothesis {
        SearchHypothesis(
            state: state,
            cost: cost,
            searchCost: searchCost,
            acousticCost: acousticCost,
            graphCost: graphCost,
            lmCost: lmCost,
            history: history,
            lmMark: lmMark,
            lmState: lmState,
            lmGraphState: lmGraphState,
            lmPendingText: lmPendingText,
            lastLabel: lastLabel,
            statePath: statePath
        )
    }
}

private final class DecoderToken {
    let debugId: Int
    let frame: Int
    var hypothesis: SearchHypothesis
    var extraCost: Float = 0
    // Runtime DeleteTokens removes every token whose cost exceeds the
    // GetCutoffHelper cutoff from the frame list, so only survivors take part
    // in the lattice/supervision/rescoring.  Our frames keep pruned tokens on
    // the linked list, so record the survivor flag explicitly.
    var survived = false
    // Set when the non-emitting work vector receives this token again after a
    // cost improvement (Kaldi re-expands it in that case).
    var closurePending = false
    var links: [DecoderForwardLink] = []
    var nextInFrame: DecoderToken?
    // Runtime HashList order (gap 6): the token chain [decoder+8] links
    // items via the same field the runtime's Item uses (its +0x10 'tail');
    // the chain runs bucket blocks in first-use order, insertion order
    // inside each block (see DecoderFrame.hashInsert).
    var hashNext: DecoderToken?

    init(debugId: Int, frame: Int, hypothesis: SearchHypothesis) {
        self.debugId = debugId
        self.frame = frame
        self.hypothesis = hypothesis
    }

    var totalCost: Float { hypothesis.cost }
}

private struct DecoderForwardLink {
    let target: DecoderToken
    let inputLabel: Int
    let outputLabel: Int
    let graphCost: Float
    let acousticCost: Float
    // First-pass LM cost carried by this arc (subset of graphCost); the
    // rescoring pass replaces it with the rescoring LM's score.
    var lmCost: Float = 0
    // Gneg component of that LM cost (the part of the stored lattice's graph
    // term that the rescoring stage keeps).
    var gnegCost: Float = 0
}

private final class DecoderFrame {
    var head: DecoderToken?
    // The runtime's frame list is append-ordered (ProcessEmitting walks the
    // list oldest-first; captured token lists match our list only in that
    // direction).  Tokens are therefore appended at the tail.
    var tail: DecoderToken?
    var tokensByKey: [SearchKey: DecoderToken] = [:]
    var mustPruneForwardLinks = true
    var mustPruneTokens = true
    // Runtime HashList order (gap 6, 2026-11-21): the per-frame token
    // container is HashList<uint64> with bucket = key % count (key =
    // (compose LM state << 32) | graph state), NOT insertion-ordered.
    // The chain: a fresh bucket's first item appends at the chain END;
    // further items of the same bucket insert right after the bucket's
    // previous latest (block = insertion order, blocks in first-use
    // order).  GetCutoffHelper (best-token tie-break), the ProcessEmitting
    // source walk (s9 evolution) and the closure work-vector build all
    // follow this chain (disassembly 0x3f20ec-0x3f2ac0 + the f16/f17
    // counter-evidence in NOTES §3.9).
    var hashHead: DecoderToken?
    var hashTail: DecoderToken?
    var hashBucketLatest: [Int: DecoderToken] = [:]

    func hashInsert(
        _ token: DecoderToken,
        key: UInt64,
        bucketCount: Int
    ) {
        let bucket = Int(key % UInt64(bucketCount))
        if let latest = hashBucketLatest[bucket] {
            token.hashNext = latest.hashNext
            latest.hashNext = token
            // Kaldi HashList::Insert (util/hash-list-inl.h): when the
            // spliced element lands at the chain end (elem->tail == NULL),
            // list_tail_ moves to it.  Without this update the stale tail's
            // next pointer gets overwritten by the next new-bucket append,
            // orphaning every token spliced after it (0039 f18: the closure
            // products for pairs 6/125, 6/171 and 6/176 vanished from the
            // chain while staying in the frame list).
            if hashTail === latest {
                hashTail = token
            }
            hashBucketLatest[bucket] = token
        } else {
            if let tail = hashTail {
                tail.hashNext = token
            } else {
                hashHead = token
            }
            hashTail = token
            hashBucketLatest[bucket] = token
        }
    }
}

private struct SearchKey: Hashable {
    // The simulator's decoder key is (LM acceptor state << 32) | graph state;
    // it does not include the textual LM context in the search key.
    let state: Int
    let lmGraphState: LMGraphState

    init(hypothesis: SearchHypothesis) {
        state = hypothesis.state
        lmGraphState = hypothesis.lmGraphState
    }

    init(state: Int, lmGraphState: LMGraphState) {
        self.state = state
        self.lmGraphState = lmGraphState
    }
}

private struct FrontierCutoff {
    let cutoff: Float
    let adaptiveBeam: Float
    let limitingConstraint: String
    let bestToken: DecoderToken?
}

private final class LabelNode {
    let previous: LabelNode?
    let label: Int
    let count: Int

    init(previous: LabelNode?, label: Int) {
        self.previous = previous
        self.label = label
        self.count = (previous?.count ?? 0) + 1
    }
}

private struct ClosureEntry {
    let state: Int
    let cost: Float
    let events: [ClosureEvent]
    let statePath: [Int]
}

private struct ClosureEvent {
    let label: Int
    let output: Int
}

private struct LMClosurePlan {
    let entry: ClosureEntry
    let addedCost: Float
    let lmState: LMState
    let lmGraphState: LMGraphState
    let pendingText: String
    let sawBoundary: Bool
    let lastLabel: Int
    let key: SearchKey
}

private enum SearchExpansion {
    case epsilon(ClosureEntry)
    case languageModel(LMClosurePlan)
}

func readTokenSymbols(_ url: URL) throws -> [String] {
    let lines = try String(contentsOf: url, encoding: .utf8)
        .split(whereSeparator: \.isNewline)
    var indexed: [Int: String] = [:]
    for line in lines {
        let fields = line.split(
            maxSplits: 1,
            omittingEmptySubsequences: true,
            whereSeparator: \.isWhitespace
        )
        guard fields.count == 2, let index = Int(fields[1]) else { continue }
        indexed[index] = String(fields[0])
    }
    guard let maximum = indexed.keys.max(), maximum >= 0 else {
        throw FSTError.invalid("empty tokens.txt")
    }
    return (0...maximum).map { indexed[$0] ?? "" }
}

/// Token-label → word-symbol resolution, split so the symbol-table scan can
/// share the decoder's single classification pass: `candidates` builds the
/// per-token candidate strings (and the combined wanted set) without
/// touching the symbol table; `resolve` maps them through the matched
/// dictionary that the single pass populated.
enum LexicalWordResolver {
    static func candidates(
        tokens: [String]
    ) -> (
        wanted: Set<String>, byToken: [[String]], excluded: Set<Int>
    ) {
        var wanted = Set<String>()
        var byToken = [[String]](repeating: [], count: tokens.count)
        for (index, token) in tokens.enumerated() {
            if ["<eps>", "<blank>", "<pad>_B", "<pad>_I"].contains(token) {
                continue
            }
            var piece = token
            if piece.hasSuffix("_B") || piece.hasSuffix("_I") {
                piece.removeLast(2)
            }
            if piece.hasPrefix("▁") { piece.removeFirst() }
            let candidates = [
                token,
                "/" + token + "/",
                piece,
                "/" + piece + "_B/",
                "/" + piece + "_I/",
            ]
            byToken[index] = candidates
            wanted.formUnion(candidates)
        }
        var excluded = Set<Int>()
        for token in [
            "<eps>", "<blank>", "<pad>_B", "<pad>_I",
            "<s>_B", "<s>_I", "</s>_B", "</s>_I",
            "<unk>_B", "<unk>_I", "▁<sil>_B", "▁<sil>_I",
        ] {
            if let index = tokens.firstIndex(of: token),
               index < tokens.count {
                excluded.insert(index)
            }
        }
        return (wanted, byToken, excluded)
    }

    static func resolve(
        byToken: [[String]], excluded: Set<Int>,
        matched: [String: Int]
    ) -> [Int?] {
        var result = [Int?](repeating: nil, count: byToken.count)
        for index in byToken.indices {
            result[index] =
                byToken[index].compactMap { matched[$0] }.first
        }
        for index in excluded { result[index] = nil }
        return result
    }
}

func lexicalWordSymbols(
    tokens: [String],
    symbols: [String]
) -> [Int?] {
    let plan = LexicalWordResolver.candidates(tokens: tokens)
    var matched: [String: Int] = [:]
    for (index, symbol) in symbols.enumerated() {
        if plan.wanted.contains(symbol), matched[symbol] == nil {
            matched[symbol] = index
        }
    }
    return LexicalWordResolver.resolve(
        byToken: plan.byToken, excluded: plan.excluded, matched: matched)
}

final class TLGDecoder {
    let graph: QuantizedFST
    let lmGraphs: [QuantizedFST]
    let lmGraphWeights: [Float]
    let tokens: [String]
    let symbols: [String]
    let labelSymbols: [Int?]
    let lm: AppleQNNLM?
    let lmWeight: Float
    let beam: Float
    let maxActive: Int
    let minActive: Int
    let beamDelta: Float
    let smallLmPruneBeamDiff: Float
    let latticeBeam: Float
    let pruneInterval: Int
    let pruneScale: Float
    let topK: Int
    let lmOracle: [Int64: (Float, Int)]?
    var recordCapMultiplier = 8
    private var transitions: [UInt64: [FSTArc]] = [:]
    private var sortedStateArcs: [Int: [FSTArc]] = [:]
    // The runtime's GetArcs returns the state's arcs sorted by ilabel
    // (captured: 1,4,8,12,... for 0007's state 1); ProcessEmitting's running
    // cutoff s9 therefore tightens in that order, and the insertion gate
    // (cost <= s9) depends on it.  Cache the sorted order per state.
    private func emissionArcs(state: Int) -> [FSTArc] {
        if let cached = sortedStateArcs[state] { return cached }
        let arcs = graph.arcs(state: state)
            .filter { $0.inputLabel != 0 }
            .sorted { $0.inputLabel < $1.inputLabel }
        sortedStateArcs[state] = arcs
        return arcs
    }

    // GetArcs(state, -1) returns the arc list in ascending ilabel order (the
    // captured emission records are strictly ascending); the runtime's
    // GetArcs does no sorting of its own — the list IS the FST's raw arc
    // order, so ties inside the ilabel==0 block keep the FST order.  The
    // closure visits that same GetArcs output; a stable sort reproduces it
    // exactly (the class-tag visit order determines the compose-state id
    // assignment, which feeds the gap-6 hash key).  The legacy unstable
    // sort stays the default until the hash order is enabled.
    private func closureArcs(state: Int) -> [FSTArc] {
        if let cached = sortedClosureArcs[state] { return cached }
        let arcs: [FSTArc]
        if hashOrderEnabled {
            arcs = graph.arcs(state: state)
                .enumerated()
                .sorted {
                    $0.element.inputLabel != $1.element.inputLabel
                        ? $0.element.inputLabel < $1.element.inputLabel
                        : $0.offset < $1.offset
                }
                .map(\.element)
        } else {
            arcs = graph.arcs(state: state)
                .sorted { $0.inputLabel < $1.inputLabel }
        }
        sortedClosureArcs[state] = arcs
        return arcs
    }
    private var sortedClosureArcs: [Int: [FSTArc]] = [:]
    // The closure loop only visits epsilon arcs and class-tag re-emissions;
    // the per-state membership is static, so cache the filtered list once
    // (state 2 alone carries 8143 word arcs the filter would re-scan per
    // pop).  Iteration order = closureArcs order restricted to the same
    // predicate, so the visit sequence is identical.
    private var expansionClosureArcs: [Int: [FSTArc]] = [:]

    private func closureExpansionArcs(state: Int) -> [FSTArc] {
        if let cached = expansionClosureArcs[state] { return cached }
        let arcs = closureArcs(state: state).filter {
            $0.inputLabel == 0 || classMarkers.contains($0.outputLabel)
        }
        expansionClosureArcs[state] = arcs
        return arcs
    }
    // Gap 6 (2026-11-21): the runtime's first-pass frame container is
    // HashList<uint64> (NOTES §3.9), fully reverse-engineered from the
    // disassembly + live probes:
    //   key = (compose LM state << 32) | graph state
    //   bucket = key % count; count starts 1000, grows only when
    //     2 x frame-token-count exceeds it (SetSize after GetCutoffHelper)
    //   chain = bucket blocks in first-use order, insertion order inside
    //   GetCutoffHelper's best-token tie-break, ProcessEmitting's source
    //   walk (s9 evolution) and ProcessNonemitting's scan all follow the
    //   chain; the closure pops the work vector from the back
    // Validated bit-exact on 0092 frames 0-16 (KH order == captured head
    // arrays; f14-f17 emret == runtime; 0039 f16 seed 1.381 / f17 seed
    // -16.003).  The residual blocker is NOT the order: from the speech
    // onset the runtime accepts 1-2 class-tag closure candidates whose
    // compose LM the local does not reproduce (0092 f17: 24/26 state-2
    // targets, the missing two at cand -8.22/-7.01 vs the local's nearest
    // -7.82; a ~1.0 per-query LM gap = the class-symbol base-word mapping
    // lane, already flagged as empirically calibrated in advanceLMState).
    // Until that lane is captured (closure-path compose queries on the
    // simulator), the hash order is opt-in: APPLE_ASR_HASH_ORDER=1.
    // Default ON since the gap-6 closure (2026-11-21 fifth round): the
    // runtime's first-pass container order (HashList buckets + closure
    // work-vector requeue + full-chain-count SetSize) is now reproduced
    // end-to-end (0092 frames 0-19 and 0039 sets/costs 125/125 at noise
    // level; compose query streams fully aligned; gate 200/200 both ways).
    // APPLE_ASR_HASH_ORDER=0 restores the legacy list-order path for
    // comparison runs.
    private let hashOrderEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_HASH_ORDER"
    ] != "0"
    // Gap 6 (2026-11-21): the runtime's first-pass frame container is
    // HashList<uint64> (NOTES §3.9).  Reproducing its order needs the
    // runtime's hash key, (compose LM state << 32) | graph state, where
    // the compose LM state is the id the ComposeDeterministicOnDemandFst
    // cache allocates per distinct (Gneg-state, RNN-state) pair in query
    // order (initial pair id 0; captured frame-0 head keys: start (0,0),
    // hub (1,0), class-tag targets (2, 1..22)).  The bucket count starts
    // at 1000 (lldb HashProbe: [decoder+0x18] = 1000 through frame 40)
    // and grows only when 2 x token-count exceeds it (SetSize after
    // GetCutoffHelper at each ProcessEmitting, 0x3f2154-0x3f2178).
    private var composeStateIds: [LMGraphState: Int] = [:]
    private var hashBucketCount = 1000

    private func composeStateId(for pair: LMGraphState) -> Int {
        if let existing = composeStateIds[pair] {
            return existing
        }
        let id = composeStateIds.count
        composeStateIds[pair] = id
        return id
    }

    private func hashKey(state: Int, composeState: Int) -> UInt64 {
        (UInt64(UInt32(truncatingIfNeeded: composeState)) << 32)
            | UInt64(UInt32(truncatingIfNeeded: state))
    }
    private var closures: [Int: [ClosureEntry]] = [:]
    private let maxPathsPerState = 2
    private var wordIDsByOutput: [Int: Int] = [:]
    private var wordIDsByLabel: [Int: Int] = [:]
    private var boundaryKinds: [Int: String] = [:]
    private var displayedLabels: [String] = []
    private var boundaryOutputs: [Bool] = []
    // Class-LM nonterminal markers (e.g. \CS-GeoBizName-start/end) are
    // consumed by the runtime's ReplaceFst and do not appear in the text.
    private var classMarkers: Set<Int> = []
    // Precomputed per-output-label symbol classes (see init).
    private var isPieceByOutput: [Bool] = []
    private var isClassByOutput: [Bool] = []
    // Memoized wordmap lookup per output label: -1 = not computed yet,
    // -2 = wordID(displaySymbol:) == nil, otherwise the word id.  The map
    // is a pure function of the label, and the string normalization +
    // dictionary lookups it replaces run on every compose query.
    private var viaSymbolByOutput: [Int] = []
    private var rnnRejectLabels: Set<Int> = []
    private let blankLabel = 1
    private let silenceLabels = [10, 11]
    var frameTrace: [[String: Any]] = []
    var lmTrace: [[String: Any]] = []
    var timing: [String: Double] = [:]
    var traceEnabled = false
    // All decoded frames (tokens + forward links); kept for lattice rescoring.
    private var latticeFrames: [DecoderFrame] = []
    private var oracleMisses = 0
    private var oracleMissLogs = 0
    private var oracleMissKeys: Set<Int64> = []
    private var oracleHitKeys: Set<Int64> = []
    private let oracleDebug = appleASRCachedEnvironment[
        "APPLE_ASR_ORACLE_DEBUG"
    ] == "1"
    // Diagnostic only: keep paths alive when the oracle has never seen a
    // (state,label) pair, so graph/pruning divergence can be measured
    // independently of LM coverage.
    private let lmDebug = appleASRCachedEnvironment[
        "APPLE_ASR_LM_DEBUG"
    ] == "1"
    private var lmDebugCount = 0
    private let oracleFallback = appleASRCachedEnvironment[
        "APPLE_ASR_ORACLE_FALLBACK"
    ] == "1"
    // APPLE_ASR_ORACLE_FALLBACK=lm scores capture misses with our own LM
    // instead of pruning them, letting an oracle capture extend the frontier
    // comparison where the runtime's on-demand queries were not all logged.
    private let oracleFallbackLM = appleASRCachedEnvironment[
        "APPLE_ASR_ORACLE_FALLBACK"
    ] == "lm"
    // APPLE_ASR_ORACLE_COMPARE=1: for every captured LM transition replay,
    // also compute our own LM cost and log the difference (LM fidelity gate).
    // APPLE_ASR_FRONTIER_DUMP=a-b dumps the per-frame token frontier
    // (state, cost) for frames a..b, for comparison against the captured
    // simulator token lists.
    // APPLE_ASR_NEVEC_DUMP=a-b dumps the nonemitting work vector
    // (lm state, graph state, cost) in stored order for frames a..b,
    // for comparison with the captured nevec events.
    private let nevecDumpFrames: ClosedRange<Int>? =
        appleASRCachedEnvironment["APPLE_ASR_NEVEC_DUMP"]
        .flatMap { raw -> ClosedRange<Int>? in
            let parts = raw.split(separator: "-")
            guard parts.count == 2, let a = Int(parts[0]),
                  let b = Int(parts[1]) else { return nil }
            return a...b
        }
    private let frontierDumpFrames: ClosedRange<Int>? =
        appleASRCachedEnvironment["APPLE_ASR_FRONTIER_DUMP"]
        .flatMap { raw -> ClosedRange<Int>? in
            let parts = raw.split(separator: "-")
            guard parts.count == 2, let a = Int(parts[0]),
                  let b = Int(parts[1]) else { return nil }
            return a...b
        }
    private let oracleCompare = appleASRCachedEnvironment[
        "APPLE_ASR_ORACLE_COMPARE"
    ] == "1"
    private var oracleCompareLogged = 0
    private var oracleCompareMaxDiff: Float = 0
    // Experiment: the captured compose stack contains Backoff(Gneg, 7 states)
    // + RecurrentNeural(QNNLM).  BigG may only participate in rescoring.
    // The RNN component of the first-pass LM is queried for lexical arcs as
    // well (captured msg_context QNN requests on word ids), even though a
    // trace restricted to the `RecurrentNeuralDeterministicFst` symbol shows
    // no hits (the evaluator is reached through a differently named wrapper /
    // ICF-folded code).  Keeping the RNN block for all outputs is the
    // measured default (174/200); disabling it for lexical labels (a
    // promising-looking but frontier-exploding variant) is opt-in.
    // Captured ProcessEmitting pre-LM prune (0x3f2890): skip an arc when
    // tok+acoustic+arc.weight - small-lm-prune-beam-diff > running cutoff,
    // WITHOUT consulting the LM.  This is the faithful rule; the earlier
    // LM-based lower bound is kept behind APPLE_ASR_PREL_LM for comparison.
    private let prelMarginEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_PREL_LM"
    ] == nil
    // Faithful ProcessEmitting expansion (disassembly 0x3f27fc-0x3f29ac):
    // one frame-global running cutoff s9 seeded with 500.0; the pre-LM gate
    // compares tok+ac+graph-small-lm-prune-beam-diff(5.0) against s9; arcs
    // are inserted unconditionally after the LM (no cost>cutoff check) and
    // s9 = min(s9, total + adaptive_beam) for every evaluated arc.  Tokens
    // are visited in the frame list order (hash-list order), never sorted.
    // Default: the runtime's own ProcessEmitting path (list-order expansion,
    // frame-global running cutoff seeded with decoder[+0x108]=500, pre-LM
    // gate with small-lm-prune-beam-diff, unconditional insertion).
    // Measured against the simulator: frontier token sets and the expansion
    // cutoff match to 0.0 through the speech onset, and the 200-sample gate is
    // equivalent (175 vs 176 for the legacy cut scheme).  The simulator path
    // is the default because it is derived by construction, not by fitting.
    // APPLE_ASR_LEGACY_EXPAND restores the pre-2026-11-15 scheme.
    private let faithfulExpand = appleASRCachedEnvironment[
        "APPLE_ASR_LEGACY_EXPAND"
    ] == nil
    // Captured runtime behaviour (traces/cutoff-0000exp.jsonl): tokens that
    // are mid-unit only expand arcs whose ilabel maps to the same acoustic
    // unit (pdf) or to the blank unit.  Tokens at a word boundary (last
    // emitted ilabel is blank, pdf 0) expand every arc.  GetArcs is called
    // with the token's last ilabel as the label argument
    // (e.g. GetArcs(95,448)), which is this same filter.
    // GetArcs' synthetic self-loops are gated by [this+0x105]==1; the
    // captured arc buffers show the flag is 0, so this stays off.
    private let syntheticLoops = appleASRCachedEnvironment[
        "APPLE_ASR_SYNTH_LOOPS"
    ] != nil
    private let unitFilterExpand = appleASRCachedEnvironment[
        "APPLE_ASR_UNIT_FILTER"
    ] != nil
    private let strictWordmap = appleASRCachedEnvironment[
        "APPLE_ASR_STRICT_WORDMAP"
    ] != nil
    private let lmOutputWanted: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_LM_OUT"
    ].flatMap { Int($0) }
    private var lmOutputLogged = 0
    // First-pass LM label mapping: the runtime's NnlmDecoderWord maps the
    // graph olabel through the wordmap's symbol table (symbolToWord) and the
    // composed LM returns no arc (captured ok=0) when the entry is the
    // sentinel 1 (e.g. wordpiece labels such as 5927 "/甚_B/", and class
    // markers like \CS-GeoBizName-start).  APPLE_ASR_WORDMAP_FALLBACK
    // restores the old display-symbol fallback for comparison.
    private var lmFinalLogged = 0
    // PruneForwardLinksFinal's LM Final term, verified against the runtime's
    // captured values (-0.50..-1.80 for aishell_0160, which match our
    // score(context, unit 0) exactly).  It is part of the runtime algorithm,
    // so it is enabled by default; APPLE_ASR_NO_LM_FINAL disables it.
    private let ctxTraceEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_CTX_TRACE"
    ] != nil
    // Logs every RecurrentNeuralDeterministicFst::GetArc query in the order
    // our decoder issues it, with the resulting state id.  The runtime's
    // state ids are allocated in query order, so this trace must line up with
    // the captured `rnnget` events for the token sets to match.
    private let rnnQueryTrace = appleASRCachedEnvironment[
        "APPLE_ASR_RNN_TRACE"
    ] != nil
    private let lmFinalEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_NO_LM_FINAL"
    ] == nil
    private let symbolMapOnly = appleASRCachedEnvironment[
        "APPLE_ASR_WORDMAP_FALLBACK"
    ] == nil
    private let rnnUnkFallback = appleASRCachedEnvironment[
        "APPLE_ASR_RNN_UNK_FALLBACK"
    ] != nil
    private let nilMapDebugEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_NILMAP_DEBUG"
    ] != nil
    // APPLE_ASR_RESCORE_ADD_LM selects the additive stored-graph reading
    // (captured 0x8f8284); the default replace-LM mode remains the 177/200
    // baseline until the lattice construction is aligned.
    private let rescoreAddLM = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_ADD_LM"
    ] != nil
    // The simulator's stored lattice is FST+Gneg; the rescoring stage drops
    // only the neural LM term and re-adds its own.  This keeps the Gneg
    // component that the first pass folded into the link's LM cost.
    private let rescoreStoredLM = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_STORED"
    ] != nil
    private let rescoreKeepLM = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_KEEP_LM"
    ] != nil
    // The runtime's captured rescore arcs carry negative LM weights (e.g.
    // -0.046875 for 0024 四), so the raw -logp must be added unclamped.  The
    // clamp stays the default until the rest of the rescore cost model is
    // aligned (it currently ranks tails slightly better with it).
    private let rescoreNegativeLM = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_NEG_LM"
    ] != nil
    // The runtime's nbest-1 selection (CompactLatticeShortestPath at
    // 0x8F76D4, feeding the linear lattice read by GetTotalCost) ranks
    // by the FULL compact-lattice weight w1+w2: captured 0039 picked the
    // 须+的 path (w1=-269.5576, tot=-238.36) over 需+的 (w1=-272.4340,
    // tot=-238.19) — the w1-only hypothesis is refuted (the old note
    // below kept for history; gap-0039.jsonl + cutoff-0039fp lattice_in
    // call-2 are the evidence).
    // Variants: "w1"  = graphCost (+stage grammar) + new RNN
    //           "w1g" = graphCost + new RNN
    //           "w1r" = graphCost − first-pass LM + new RNN
    //           "w1rb"= graphCost − first-pass LM (+stage grammar) + new RNN
    private let rescoreRankMode = appleASRCachedEnvironment[
        "APPLE_ASR_RANK"
    ] ?? ""
    private var rescoreRankW1: Bool { !rescoreRankMode.isEmpty }
    private let arcTraceFrame: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_ARC_TRACE"
    ].flatMap { Int($0) }
    private let lmTraceFrame: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_LMQ_TRACE"
    ].flatMap { Int($0) }
    private let rescoreDebugEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_DEBUG"
    ] != nil
    // The runtime's DeleteTokens drops cut-off tokens before GetRawLattice,
    // so the rescoring lattice only contains survivors.  This env restores
    // the old all-tokens enumeration for comparison.
    private let rescoreAllLinks = appleASRCachedEnvironment[
        "APPLE_ASR_RESCORE_ALL_LINKS"
    ] != nil
    private let rnnNonterminalOnly = appleASRCachedEnvironment[
        "APPLE_ASR_RNN_NONTERM_ONLY"
    ] != nil
    private let frame0Debug = appleASRCachedEnvironment[
        "APPLE_ASR_FRAME0"
    ] != nil
    private let noExpandCut = appleASRCachedEnvironment[
        "APPLE_ASR_NO_EXPAND_CUT"
    ] != nil
    // Default: the measured 174/200 global-cutoff expansion.  The
    // per-source-token cutoff visible in ProcessEmitting's disassembly is
    // available with APPLE_ASR_PER_TOKEN_EXPAND (it keeps the runtime's raw
    // frontier sizes but is much slower in Swift).
    private let globalExpandCut = appleASRCachedEnvironment[
        "APPLE_ASR_PER_TOKEN_EXPAND"
    ] == nil
    private let globalCutEnv = appleASRCachedEnvironment[
        "APPLE_ASR_GLOBAL_EXPAND_CUT"
    ] != nil
    private let absoluteExpandCut = appleASRCachedEnvironment[
        "APPLE_ASR_EXPAND_ABS"
    ] != nil
    private let expandBeamOverride: Float? = ProcessInfo.processInfo
        .environment["APPLE_ASR_EXPAND_BEAM"].flatMap { Float($0) }
    private let noLaneMerge = appleASRCachedEnvironment[
        "APPLE_ASR_NO_LANE_MERGE"
    ] != nil
    private let rnnOnlyLM = appleASRCachedEnvironment[
        "APPLE_ASR_LM_RNN_ONLY"
    ] == "1"
    private let stateTraceHandle: FileHandle? = {
        guard let path = appleASRCachedEnvironment[
            "APPLE_ASR_STATE_TRACE"
        ], !path.isEmpty else { return nil }
        FileManager.default.createFile(atPath: path, contents: nil)
        return FileHandle(forWritingAtPath: path)
    }()
    private let queryTraceHandle: FileHandle? = {
        guard let path = appleASRCachedEnvironment[
            "APPLE_ASR_QUERY_TRACE"
        ], !path.isEmpty else { return nil }
        FileManager.default.createFile(atPath: path, contents: nil)
        return FileHandle(forWritingAtPath: path)
    }()
    private var currentFrame = 0
    private var stateBuffer = Data()
    private var queryBuffer = Data()

    private func traceState(_ frame: Int, _ state: Int) {
        guard stateTraceHandle != nil else { return }
        stateBuffer.append(Data("\(frame)\t\(state)\n".utf8))
        if stateBuffer.count > 65536 {
            stateTraceHandle?.write(stateBuffer)
            stateBuffer.removeAll(keepingCapacity: true)
        }
    }

    private lazy var lmDumpHandle: FileHandle? = {
        guard let path = appleASRCachedEnvironment[
            "APPLE_ASR_LMDUMP"
        ] else { return nil }
        FileManager.default.createFile(atPath: path, contents: nil)
        return FileHandle(forWritingAtPath: path)
    }()

    private func traceQuery(_ state: Int, _ output: Int) {
        guard queryTraceHandle != nil else { return }
        queryBuffer.append(Data("\(currentFrame)\t\(state)\t\(output)\n".utf8))
        if queryBuffer.count > 65536 {
            queryTraceHandle?.write(queryBuffer)
            queryBuffer.removeAll(keepingCapacity: true)
        }
    }

    deinit {
        if !stateBuffer.isEmpty { stateTraceHandle?.write(stateBuffer) }
        if !queryBuffer.isEmpty { queryTraceHandle?.write(queryBuffer) }
    }

    private var nextDebugTokenID = 0
    var nilReject = 0
    var nilMapped = 0
    var nilRnnState = 0
    var nilBigG = 0
    var nilMapLogged = 0
    private let traceFullHistograms = appleASRCachedEnvironment[
        "APPLE_ASR_TRACE_FULL_HISTOGRAMS"
    ] == "1"
    // Read once: ProcessInfo.environment re-parses the environment on every
    // access, which is catastrophic inside per-token loops.
    private let noEmitSkip = appleASRCachedEnvironment[
        "APPLE_ASR_NO_EMIT_SKIP"
    ] == "1"
    // libc++ unordered_map iterates its node chain newest-first; the runtime's
    // per-frame token iteration follows that order, which fixes the s9
    // tightening sequence.  APPLE_ASR_REVERSE_TOKENS reproduces it.
    private let reverseTokenOrder = appleASRCachedEnvironment[
        "APPLE_ASR_REVERSE_TOKENS"
    ] != nil
    private let noSortTokens = appleASRCachedEnvironment[
        "APPLE_ASR_NO_TOKEN_SORT"
    ] == "1"
    private let closureTraceFrame: Int? = appleASRCachedEnvironment[
        "APPLE_ASR_CLOSURE_TRACE"
    ].flatMap { Int($0) }
    private var decodeFrameIndex = -1
    // One CQ stderr line per compose query in execution order (see the
    // advanceLMState wrapper).
    private let composeSeqTrace = appleASRCachedEnvironment[
        "APPLE_ASR_COMPOSE_SEQ"
    ] != nil
    // Kaldi inserts non-emitting candidates without consulting the cutoff
    // (the captured frame lists keep tokens above the nonemit bound); the
    // cutoff only gates arc expansion and later pruning.
    private let closureFrameCut = appleASRCachedEnvironment[
        "APPLE_ASR_CLOSURE_FRAMECUT"
    ] != nil
    private let nonemitDebug = appleASRCachedEnvironment[
        "APPLE_ASR_NONEMIT_DEBUG"
    ] == "1"
    private let progressDebug = appleASRCachedEnvironment[
        "APPLE_ASR_PROGRESS"
    ] == "1"
    // The runtime's BackoffDeterministicOnDemandFst Start() is not the raw
    // file start state; allow overriding it while we pin down the object.
    private let bigGStartOverride = Int(
        appleASRCachedEnvironment["APPLE_ASR_BIGG_START"] ?? ""
    )
    // Diagnostic knob: limit how many bigG lanes participate in the search
    // (default: all).  The simulator composes them into one on-demand LM.
    private let lmLaneLimit = Int(
        appleASRCachedEnvironment["APPLE_ASR_LM_LANES"] ?? ""
    ) ?? 1
    // APPLE_ASR_PIECE_LM=1 keeps /X_B/ /X_I/ piece arcs alive through the
    // shared OOV path (see advanceLMState).  en_US (big-G 3-lane asset)
    // defaults to that path: the runtime's mix-facing RNN accepts piece
    // labels through the OOV word (interp mix dumps, traces/interp-en6:
    // main-lane weight 18.705 = -logp(word1|ctx)+bias at ctx [2,3]).
    // "0" forces the zh-style rejection for A/B comparison.
    private let pieceLMOverride = appleASRCachedEnvironment[
        "APPLE_ASR_PIECE_LM"
    ]
    // The simulator composes a BackoffDeterministicOnDemandFst (bigG FST)
    // with a LeftContextDeterministicOnDemandFst<RecurrentNeuralDeterministicFst>
    // (QNNLM) through fst::ComposeDeterministicOnDemandFst.  Composition means
    // both components must return an arc and the costs add.  Intern the RNN
    // context into an integer search state, exactly like the real object does.
    private struct BigGArc {
        let cost: Float
        let state: Int
        // en_US probability-mix lanes: the main-lane (Gneg) cost when its
        // arc exists, plus the big-G lane costs (nil = no arc).  The zh
        // paths leave these at their defaults.
        var mixMain: Float? = nil
        var mixLanes: [Float?] = []
    }
    private var bigGAdvanceCache: [Int64: BigGArc] = [:]
    // en_US big-G probability mix: per-hypothesis (Gneg, bigG-1, bigG-2)
    // states interned into one integer, mirroring the runtime's component
    // state packing (the two-lane A/B keeps its pair table).
    private var laneTripleToState: [Int64: Int] = [:]
    private var laneTripleStates: [(Int, Int, Int)] = []
    private var mixLaneCosts: [Float?] = []
    private var mixMainPresent = false
    private var bigGMixEnabled: Bool { lmGraphs.count >= 3 }

    private let bigGCacheEnabled = appleASRCachedEnvironment[
        "APPLE_ASR_BIGG_CACHE"
    ] != nil

    private func bigGCacheKey(_ state: Int, _ label: Int) -> (Float, Int)? {
        guard bigGCacheEnabled else { return nil }
        let key = (Int64(state) << 32)
            | Int64(UInt32(truncatingIfNeeded: label))
        guard let cached = bigGAdvanceCache[key] else { return nil }
        return (cached.cost, cached.state)
    }

    private func bigGCacheArc(_ state: Int, _ label: Int) -> BigGArc? {
        guard bigGCacheEnabled else { return nil }
        let key = (Int64(state) << 32)
            | Int64(UInt32(truncatingIfNeeded: label))
        return bigGAdvanceCache[key]
    }

    private func bigGStore(
        _ state: Int,
        _ label: Int,
        _ cost: Float,
        _ destination: Int,
        mixMain: Float? = nil,
        mixLanes: [Float?] = []
    ) {
        guard bigGCacheEnabled else { return }
        let key = (Int64(state) << 32)
            | Int64(UInt32(truncatingIfNeeded: label))
        bigGAdvanceCache[key] = BigGArc(
            cost: cost, state: destination,
            mixMain: mixMain, mixLanes: mixLanes
        )
    }

    private struct RNNArc {
        let valid: Bool
        let cost: Float
        let nextState: Int
        let nextContext: LMState
    }
    private var rnnContextToState: [LMState: Int] = [:]
    private var rnnStateToContext: [LMState] = [
        // The runtime RecurrentNeuralDeterministicFst state 0 holds the
        // begin-of-sentence context vector [2] (captured rn_context [2]).
        LMState(history: [2])
    ]
    private var rnnArcCache: [Int64: RNNArc] = [:]
    // Interpolated bigG uses a product state of the component FSTs; intern it
    // into one integer (the runtime packs component states similarly).
    private var lanePairToState: [Int64: Int] = [:]
    private var lanePairStates: [(Int, Int)] = []

    init(
        graph: QuantizedFST,
        lmGraphs: [QuantizedFST],
        lmGraphWeights: [Float],
        tokens: [String],
        symbols: [String],
        lm: AppleQNNLM?,
        lmWeight: Float = 1,
        beam: Float = 13,
        maxActive: Int = 1000,
        minActive: Int = 0,
        beamDelta: Float = 0.5,
        latticeBeam: Float = 5,
        smallLmPruneBeamDiff: Float = 5,
        pruneInterval: Int = 10,
        pruneScale: Float = 0.1,
        topK: Int = 12,
        lmOracle: [Int64: (Float, Int)]? = nil,
        lmeTemplateSymbols: [String] = []
    ) {
        self.graph = graph
        self.lmGraphs = lmGraphs
        self.lmGraphWeights = lmGraphWeights
        self.tokens = tokens
        self.symbols = symbols
        // Single pass over the output-symbol table computing every
        // per-symbol classification (boundary/piece/class marker, LME
        // template rejection, and the lexical-word candidate matches);
        // the previous one-map-per-table form walked the 371k symbols four
        // separate times.
        let lexicalPlan = LexicalWordResolver.candidates(tokens: tokens)
        let lmeTemplates = Set(lmeTemplateSymbols)
        var matchedSymbols: [String: Int] = [:]
        var boundaryTable = [Bool]()
        var pieceTable = [Bool]()
        var classTable = [Bool]()
        boundaryTable.reserveCapacity(symbols.count)
        pieceTable.reserveCapacity(symbols.count)
        classTable.reserveCapacity(symbols.count)
        for (index, symbol) in symbols.enumerated() {
            let first = symbol.utf8.first
            let last = symbol.utf8.last
            let slash: UInt8 = UInt8(ascii: "/")
            let isPiece = first == slash || last == slash
            pieceTable.append(isPiece)
            if last == slash {
                boundaryTable.append(
                    symbol.hasSuffix("_B/") || symbol.hasSuffix("_S/"))
            } else {
                boundaryTable.append(false)
            }
            if first == UInt8(ascii: "\\") {
                let isClass = symbol.hasPrefix("\\NT-")
                    || symbol.hasPrefix("\\CS-")
                classTable.append(isClass)
                if symbol.hasPrefix("\\CS-") {
                    classMarkers.insert(index)
                }
            } else {
                classTable.append(false)
            }
            if !lmeTemplates.isEmpty, lmeTemplates.contains(symbol) {
                rnnRejectLabels.insert(index)
            }
            if lexicalPlan.wanted.contains(symbol),
               matchedSymbols[symbol] == nil {
                matchedSymbols[symbol] = index
            }
        }
        boundaryOutputs = boundaryTable
        isPieceByOutput = pieceTable
        isClassByOutput = classTable
        labelSymbols = LexicalWordResolver.resolve(
            byToken: lexicalPlan.byToken,
            excluded: lexicalPlan.excluded,
            matched: matchedSymbols)
        self.lm = lm
        self.lmWeight = lmWeight
        self.beam = beam
        self.maxActive = maxActive
        self.minActive = minActive
        self.beamDelta = beamDelta
        self.smallLmPruneBeamDiff = smallLmPruneBeamDiff
        self.latticeBeam = latticeBeam
        self.pruneInterval = max(1, pruneInterval)
        self.pruneScale = pruneScale
        self.topK = topK
        self.lmOracle = lmOracle
        displayedLabels.reserveCapacity(tokens.count)
        for label in tokens.indices {
            var value = tokens[label]
            if label == blankLabel || silenceLabels.contains(label) {
                value = ""
            } else {
                if value.hasSuffix("_B") || value.hasSuffix("_I") {
                    value.removeLast(2)
                }
                if value.hasPrefix("▁") { value.removeFirst() }
                if let slash = value.firstIndex(of: "\\") {
                    value = String(value[..<slash])
                }
            }
            displayedLabels.append(value)
        }
        viaSymbolByOutput = [Int](
            repeating: -1, count: symbols.count)
        rnnContextToState[LMState(history: [2])] = 0
        lanePairStates = [(
            lmGraphs.first?.layout.startState ?? 0,
            lmGraphs.count > 1 ? lmGraphs[1].layout.startState : 0
        )]
        if lmGraphs.count >= 3 {
            laneTripleStates = [(
                lmGraphs[0].layout.startState,
                lmGraphs[1].layout.startState,
                lmGraphs[2].layout.startState
            )]
        }
        if let lm {
            for (label, value) in labelSymbols.enumerated() {
                guard let symbol = value, symbol < symbols.count else { continue }
                if let word = lm.wordMap.wordID(
                    displaySymbol: symbols[symbol], symbolIndex: symbol
                ) {
                    // Transition labels and word-symbol IDs are separate
                    // namespaces.  Mixing them corrupts LM history whenever
                    // the two numeric IDs happen to collide.
                    wordIDsByOutput[symbol] = word
                    wordIDsByLabel[label] = word
                }
            }
        }
    }

    private func frontierCutoff(frame: DecoderFrame) -> FrontierCutoff? {
        // GetCutoffHelper (0x3f3084) walks the frame's token chain
        // head->next and stores the best-token out-param only on STRICT
        // improvement (ccmp mi), so cost ties resolve to whichever tied
        // token the walk reaches first.  That chain is the HashList order
        // (NOTES §3.9: bucket blocks in first-use order, insertion order
        // inside; 0039 f16 ties state-0 before the hub and f17 ties
        // state-10551 before state-1823 — jointly impossible for any
        // insertion-order walk).  Walk the hash chain here.
        var costs: [Float] = []
        costs.reserveCapacity(256)
        var best: Float = .infinity
        var maxCost: Float = -.infinity
        var bestToken: DecoderToken?
        var token = hashOrderEnabled ? frame.hashHead : frame.head
        while let current = token {
            costs.append(current.totalCost)
            if current.totalCost < best {
                best = current.totalCost
                bestToken = current
            }
            if current.totalCost > maxCost {
                maxCost = current.totalCost
            }
            token = hashOrderEnabled
                ? current.hashNext : current.nextInFrame
        }
        guard !costs.isEmpty else { return nil }

        func nthElement(_ k: Int) -> Float {
            var values = costs
            var low = 0
            var high = values.count - 1
            while low < high {
                let pivot = values[(low + high) / 2]
                var left = low
                var right = high
                while left <= right {
                    while values[left] < pivot { left += 1 }
                    while values[right] > pivot { right -= 1 }
                    if left <= right {
                        values.swapAt(left, right)
                        left += 1
                        if right == 0 { break }
                        right -= 1
                    }
                }
                if k <= right {
                    high = right
                } else if k >= left {
                    low = left
                } else {
                    return values[k]
                }
            }
            return values[k]
        }

        let beamCutoff = best + beam
        let maxActiveCutoff: Float = costs.count > maxActive
            ? nthElement(maxActive)
            : .infinity
        // GetCutoffHelper (0x3f3084) returns the min-active extension value
        // nth(min(count-1, 50)) when it is looser than best+beam, and
        // best+beam otherwise; beam-delta (config[0x1c] = 0.5) is only added
        // to the adaptive out-param, never to the returned cutoff.  Verified
        // against the captured gate register s8 per frame: 17 -> max cost
        // (-7.3607 = nth(21)), 18 -> -5.5183 (nth(40)), 19..24 -> nth(50),
        // 16 -> best+beam (-16.0261) because nth(23) is tighter.
        var cutoff = beamCutoff
        var constraint = "beam"
        if minActive > 0 && costs.count > 1 {
            let k = min(costs.count - 1, minActive)
            let extended = nthElement(k)
            if extended > cutoff {
                cutoff = extended
                constraint = "min-active"
            }
        }
        if maxActiveCutoff < cutoff {
            cutoff = maxActiveCutoff
            constraint = "max-active"
        }
        // Captured adaptive beam (sp+0xbc): the beam fallback stores the beam
        // itself (frame 16 = 16.0 exactly); nth-element branches store
        // cutoff - best + beam-delta (frame 19: -7.953 + 35.992 + 0.5 =
        // 28.539).
        let adaptiveBeam = constraint == "beam"
            ? beam : cutoff - best + beamDelta
        return FrontierCutoff(
            cutoff: cutoff,
            adaptiveBeam: adaptiveBeam,
            limitingConstraint: constraint,
            bestToken: bestToken
        )
    }

    private func hasEpsilonArcs(from state: Int) -> Bool {
        graph.arcs(state: state, label: 0).isEmpty == false
    }

    private func deleteForwardLinks(_ token: DecoderToken) {
        token.links.removeAll(keepingCapacity: true)
    }

    private func findOrAddToken(
        frame: DecoderFrame,
        key: SearchKey,
        hypothesis: SearchHypothesis,
        changed: inout Bool,
        created: inout Bool,
        debugArc: FSTArc? = nil,
        debugSource: DecoderToken? = nil
    ) -> DecoderToken {
        created = false
        if let existing = frame.tokensByKey[key] {
            if hypothesis.cost < existing.totalCost {
                if nonemitDebug, nextDebugTokenID <= 64 {
                    fputs(
                        "update src=\(debugSource?.debugId ?? -1) "
                            + "dst=\(existing.debugId) "
                            + "state=\(key.state) "
                            + "lm_graph=(\(key.lmGraphState.first),"
                            + "\(key.lmGraphState.second)) "
                            + "old=\(existing.totalCost) "
                            + "new=\(hypothesis.cost) "
                            + "arc=\(String(describing: debugArc))\n",
                        stderr
                    )
                    nextDebugTokenID += 1
                }
                existing.hypothesis = hypothesis
                changed = true
            } else {
                changed = false
            }
            return existing
        }
        let token = DecoderToken(
            debugId: nextDebugTokenID,
            frame: 0,
            hypothesis: hypothesis
        )
        if nonemitDebug, nextDebugTokenID <= 64 {
            fputs(
                "insert src=\(debugSource?.debugId ?? -1) "
                    + "dst=\(token.debugId) "
                    + "state=\(key.state) "
                    + "lm_graph=(\(key.lmGraphState.first),"
                    + "\(key.lmGraphState.second)) "
                    + "new=\(hypothesis.cost) "
                    + "arc=\(String(describing: debugArc))\n",
                stderr
            )
        }
        nextDebugTokenID += 1
        // The runtime iterates its frame tokens newest-first in the
        // expansion phase (empirically verified: the captured expansion
        // sequence matches this order for its leading entries; the captured
        // list order itself reflects the hash container, not the iteration).
        token.nextInFrame = frame.head
        frame.head = token
        if frame.tail == nil { frame.tail = token }
        frame.tokensByKey[key] = token
        // Runtime HashList insert (gap 6): every FindOrAddToken creation
        // lands in the frame's hash chain under the compose-state key.
        frame.hashInsert(
            token,
            key: hashKey(
                state: key.state,
                composeState: composeStateIds[key.lmGraphState] ?? 0
            ),
            bucketCount: hashBucketCount
        )
        changed = true
        created = true
        return token
    }

    private func processNonemitting(
        frame: DecoderFrame,
        bound: Float? = nil,
        candidateBound: Float? = nil
    ) throws {
        // Kaldi's FindOrAddToken inserts non-emitting candidates without a
        // cutoff check; the captured frame lists keep products with costs
        // above the emret bound (pre_count(19) for 0007 contains tokens up to
        // -7.03 while the bound is -8.862).  The insertion gate is the frame
        // cutoff from GetCutoffHelper plus beam-delta (min-active extension).
        var insertionCutoff: Float = .infinity
        let debug = nonemitDebug
        var queuePops = 0
        var closureAttempts = 0
        var closureArcSkip = 0
        var closureCandSkip = 0
        var closureLmNil = 0
        var closureInserted = 0
        var maxQueue = 0
        var maxTokenCount = frame.tokensByKey.count
        var maxFanout = 0
        var bestCost = Float.infinity
        var scan = frame.head
        while let current = scan {
            bestCost = min(bestCost, current.totalCost)
            scan = current.nextInFrame
        }
        // ProcessNonemitting's disassembly takes its cutoff from the caller:
        // the value ProcessEmitting returns (its final running arc cutoff).
        // APPLE_ASR_CLOSURE_BOUND selects that faithful form; the default
        // keeps the historical best+beam bound.
        let cutoff = bound ?? (bestCost + beam)
        // Non-emitting insertion gate: the captured frame lists keep
        // products above the emret bound, but they are bounded by the frame
        // cutoff (min-active extended) plus beam-delta when available.
        insertionCutoff = candidateBound ?? bound ?? cutoff
        // The runtime's nonemitting work vector holds only the tokens created
        // during this frame (FindOrAddToken queues new tokens); pre-existing
        // list entries are not re-expanded.  Captured nevec counts confirm the
        // vector is smaller than the frame list (0010 frame 22: 15 vs 29).
        var queue: [DecoderToken] = []
        var token = hashOrderEnabled ? frame.hashHead : frame.head
        while let current = token {
            if current.closurePending {
                queue.append(current)
            }
            token = hashOrderEnabled
                ? current.hashNext : current.nextInFrame
        }
        // ProcessNonemitting builds its work vector by scanning the frame's
        // chain and then pops entries from the BACK (0x3f00c8).  The runtime
        // chain is the hash order (gap 6): scanning it and popping with
        // popLast processes tokens in reverse hash order without an extra
        // reverse.  The legacy path scans our newest-at-head list and needs
        // the reverse to pop newest-first.
        if !hashOrderEnabled {
            queue.reverse()
        }
        if let range = nevecDumpFrames, range.contains(decodeFrameIndex) {
            for t in queue {
                fputs("NV \(decodeFrameIndex) \(t.hypothesis.lmGraphState.first) "
                    + "\(t.hypothesis.state) \(t.hypothesis.cost)\n",
                    stderr)
            }
        }
        // Apple's nonemitting closure is a strict work-vector replay of the
        // runtime (ProcessNonemitting 0x3eff48): the vector starts with every
        // frame token (chain scan 0x3effc4-0x3f0054) and is popped from the
        // back; FindOrAddToken pushes the product back onto the vector
        // whenever the token was created OR its cost improved (0x3f0358:
        // improvement stores the new cost then w22=1 -> 0x3f03c0 cbz w22 ->
        // 0x3f03ec push_back), so improved keys are re-expanded when their
        // re-pushed entry pops.  There is no per-key "processed" set; each
        // vector entry is expanded exactly once, at its pop, gated only by
        // token cost > bound (0x3f00e0).  Re-pushes terminate because the
        // epsilon subgraph is acyclic (word-end -> junction 0 -> hub 1 ->
        // class-tag dead end) and costs strictly decrease per key.
        let closureTrace = appleASRCachedEnvironment[
            "APPLE_ASR_CLOSURE_TRACE"
        ].flatMap { Int($0) }
        while let source = queue.popLast() {
            if closureTrace == decodeFrameIndex {
                fputs("NE src f=\(decodeFrameIndex) "
                    + "state=\(source.hypothesis.state) "
                    + "lm=\(source.hypothesis.lmGraphState.first)/"
                    + "\(source.hypothesis.lmGraphState.second) "
                    + "cost=\(source.totalCost)\n", stderr)
            }
            source.closurePending = false
            queuePops += 1
            maxQueue = max(maxQueue, queue.count)
            maxTokenCount = max(maxTokenCount, frame.tokensByKey.count)
            // 0x3f00e0: skip only when token.cost > bound (strict).
            if source.totalCost > cutoff { continue }
            deleteForwardLinks(source)
            let sourceHypothesis = source.hypothesis
            let allSourceArcs = closureExpansionArcs(
                state: sourceHypothesis.state
            )
            maxFanout = max(maxFanout, allSourceArcs.count)
            // Captured decoder flag [this+0x127]&1 == 1: the non-emitting
            // phase also emits *class-tag* arcs (emitClassTag, 0x3f0b38) —
            // arcs whose olabel is a class marker (\CS-*).  Those are the
            // blank-chain re-emissions that the runtime's frame lists carry
            // (0007 pre_count(17) has state 0/1 tokens at -16.371).
            // closureExpansionArcs pre-applies the same
            // ilabel==0 || classMarkers.contains(olabel) filter.
            for arc in allSourceArcs {
                closureAttempts += 1
                // ProcessNonemitting disassembly: before asking the LM for an
                // out-of-range olabel it computes
                //   cost = source_cost + arc_weight - [this+0xe8]
                // and skips the arc when cost > this->beam.  [this+0xe8] is
                // 5.0 (small-lm-prune-beam-diff).  [this+0xec]/[+0xf0] are -1,
                // so every arc takes this out-of-range path.
                let arcCost = source.totalCost + arc.weight
                if arcCost - 5.0 > cutoff {
                    closureArcSkip += 1
                    continue
                }
                guard let candidate = try closureCandidateSingle(
                    hypothesis: sourceHypothesis,
                    destination: arc.destination,
                    cost: arc.weight,
                    output: arc.outputLabel
                ) else {
                    closureLmNil += 1
                    continue
                }
                if (nonemitDebug && nextDebugTokenID <= 64)
                    || closureTraceFrame == decodeFrameIndex {
                    fputs("closure attempt f=\(decodeFrameIndex) "
                        + "out=\(arc.outputLabel) "
                        + "src=\(source.totalCost) arc=\(arc.weight) "
                        + "cand=\(candidate.cost) cutoff=\(insertionCutoff) "
                        + "dest=\(arc.destination) "
                        + "lm=\(candidate.lmGraphState.first)/"
                        + "\(candidate.lmGraphState.second) "
                        + "ctx=\(contextWords(sourceHypothesis.lmState).suffix(4)) "
                        + "rnn=\(sourceHypothesis.lmGraphState.second)\n",
                        stderr)
                }
                // 0x3f023c: the closure inserts only when
                // candidate.cost < bound (fcmp s10,s8 / b.pl skips >=).
                if candidate.cost >= insertionCutoff {
                    closureCandSkip += 1
                    continue
                }
                var changed = false
                var created = false
                let target = findOrAddToken(
                    frame: frame,
                    key: candidate.key,
                    hypothesis: candidate,
                    changed: &changed,
                    created: &created,
                    debugArc: arc,
                    debugSource: source
                )
                source.links.append(
                    DecoderForwardLink(
                        target: target,
                        inputLabel: 0,
                        outputLabel: arc.outputLabel,
                        graphCost: candidate.cost - source.totalCost,
                        acousticCost: 0,
                        lmCost: candidate.cost - source.totalCost
                            - arc.weight
                    )
                )
                // 0x3f03c0/0x3f03ec: the product is pushed back onto the work
                // vector when the token was newly created OR its cost
                // improved (w22=1), so the re-pushed entry pops later and the
                // improved key is re-expanded.  Updates that do not lower the
                // cost (w22=0) fall through to the next arc.
                if created || changed {
                    closureInserted += 1
                    target.closurePending = true
                    queue.append(target)
                }
            }
            if debug && queuePops % 100_000 == 0 {
                fputs(
                    "nonemit pops=\(queuePops) queue=\(queue.count) "
                        + "tokens=\(frame.tokensByKey.count) "
                        + "max_tokens=\(maxTokenCount)\n",
                    stderr
                )
            }
        }
        if debug {
            fputs(
                "nonemit done pops=\(queuePops) max_queue=\(maxQueue) "
                    + "attempts=\(closureAttempts) arcSkip=\(closureArcSkip) "
                    + "candSkip=\(closureCandSkip) lmNil=\(closureLmNil) "
                    + "ins=\(closureInserted) "
                    + "tokens=\(frame.tokensByKey.count) "
                    + "max_tokens=\(maxTokenCount) "
                    + "max_fanout=\(maxFanout)\n",
                stderr
            )
        }
    }

    // Captured PruneForwardLinks call carries (delta=0.5, [this+0xc0]=5.0,
    // beam_field=2.0); the token-keeping threshold may be the 2.0 field.
    private let pruneLinkBeam = appleASRCachedEnvironment[
        "APPLE_ASR_PRUNE_BEAM"
    ].flatMap { Float($0) } ?? 5.0

    // Kaldi's PruneActiveTokens calls PruneForwardLinks unconditionally for
    // every frame from cur-1 down to 0 on each prune interval; the local
    // mustPruneForwardLinks flag scheme skips frames whose extras did not
    // change, which leaves targets that gained their extra in an earlier
    // walk un-repruned.  APPLE_ASR_PRUNE_ALL=1 restores the unconditional
    // walk for A/B.
    private let pruneAllFrames = appleASRCachedEnvironment[
        "APPLE_ASR_PRUNE_ALL"
    ] != nil

    // Gap-6 evidence channel: per-pass per-link prune decisions, mirroring
    // the runtime's linkextra capture (tools/Gap6Trace.py) for timeline
    // diffing.  APPLE_ASR_PRUNE_TRACE=<path> writes one PL line per
    // (walk, frame-pass, link) evaluation, plus PD lines for removed
    // tokens.
    private lazy var pruneTraceHandle: FileHandle? = {
        guard let path = appleASRCachedEnvironment[
            "APPLE_ASR_PRUNE_TRACE"
        ], !path.isEmpty else { return nil }
        FileManager.default.createFile(atPath: path, contents: nil)
        return FileHandle(forWritingAtPath: path)
    }()
    private var pruneWalkSerial = 0

    private func pruneForwardLinks(
        frame: DecoderFrame,
        frameIndex: Int,
        delta: Float,
        extraCostsChanged: inout Bool,
        linksPruned: inout Bool
    ) {
        let pruneMarginDebug = appleASRCachedEnvironment[
            "APPLE_ASR_PRUNE_MARGIN"
        ] != nil
        let pruneTrace = pruneTraceHandle
        var changed = true
        while changed {
            changed = false
            var token = frame.head
            while let current = token {
                var tokenExtraCost = Float.infinity
                var retained: [DecoderForwardLink]?
                for (index, link) in current.links.enumerated() {
                    var linkExtraCost = link.target.extraCost
                        + (current.totalCost
                            + link.acousticCost
                            + link.graphCost
                            - link.target.totalCost)
                    if let pruneTrace, !linkExtraCost.isNaN {
                        let line = "PL w=\(pruneWalkSerial) "
                            + "f=\(frameIndex) "
                            + "src=\(current.debugId) "
                            + "tgt=\(link.target.debugId) "
                            + "il=\(link.inputLabel) "
                            + "ol=\(link.outputLabel) "
                            + "gr=\(link.graphCost) "
                            + "ac=\(link.acousticCost) "
                            + "e=\(linkExtraCost)\n"
                        pruneTrace.write(Data(line.utf8))
                    }
                    if linkExtraCost > pruneLinkBeam {
                        linksPruned = true
                        if retained == nil {
                            retained = Array(current.links[..<index])
                        }
                        if pruneMarginDebug,
                           linkExtraCost < pruneLinkBeam + 2 {
                            fputs("dmargin f=\(decodeFrameIndex) "
                                + "ol=\(link.outputLabel) "
                                + "e=\(linkExtraCost) "
                                + "tgtextra=\(link.target.extraCost)\n",
                                stderr)
                        }
                        continue
                    }
                    if linkExtraCost < 0 {
                        linkExtraCost = 0
                    }
                    tokenExtraCost = min(tokenExtraCost, linkExtraCost)
                    retained?.append(link)
                }
                if let retained {
                    current.links = retained
                }
                if abs(tokenExtraCost - current.extraCost) > delta {
                    changed = true
                    extraCostsChanged = true
                }
                current.extraCost = tokenExtraCost
                token = current.nextInFrame
            }
        }
    }

    @discardableResult
    private func pruneTokensForFrame(_ frame: DecoderFrame) -> Int {
        var removed = 0
        var previous: DecoderToken?
        var token = frame.head
        while let current = token {
            let next = current.nextInFrame
            if current.extraCost == Float.infinity {
                if let pruneTraceHandle {
                    let line = "PD t=\(current.debugId) "
                        + "state=\(current.hypothesis.state)\n"
                    pruneTraceHandle.write(Data(line.utf8))
                }
                if let previous {
                    previous.nextInFrame = next
                } else {
                    frame.head = next
                }
                if frame.tail === current { frame.tail = previous }
                frame.tokensByKey.removeValue(forKey: current.hypothesis.key)
                removed += 1
            } else {
                previous = current
            }
            token = next
        }
        return removed
    }

    @discardableResult
    private func pruneActiveTokens(
        frames: [DecoderFrame],
        currentFramePlusOne: Int
    ) -> Int {
        guard currentFramePlusOne >= 0 else { return 0 }
        pruneWalkSerial += 1
        let before = frames.reduce(0) { $0 + $1.tokensByKey.count }
        for f in stride(
            from: currentFramePlusOne - 1,
            through: 0,
            by: -1
        ) {
            if frames[f].mustPruneForwardLinks || pruneAllFrames {
                var extraCostsChanged = false
                var linksPruned = false
                pruneForwardLinks(
                    frame: frames[f],
                    frameIndex: f,
                    delta: latticeBeam * pruneScale,
                    extraCostsChanged: &extraCostsChanged,
                    linksPruned: &linksPruned
                )
                if extraCostsChanged && f > 0 {
                    frames[f - 1].mustPruneForwardLinks = true
                }
                if linksPruned {
                    frames[f].mustPruneTokens = true
                }
                frames[f].mustPruneForwardLinks = false
            }
            if f + 1 < currentFramePlusOne
                && frames[f + 1].mustPruneTokens {
                _ = pruneTokensForFrame(frames[f + 1])
                frames[f + 1].mustPruneTokens = false
            }
        }
        let after = frames.reduce(0) { $0 + $1.tokensByKey.count }
        return before - after
    }

    private func closure(_ state: Int) -> [ClosureEntry] {
        if let cached = closures[state] { return cached }
        var entries: [ClosureEntry] = []
        var visited: Set<Int> = []
        var serial = 0
        var queue: [(Float, Int, Int, [ClosureEvent], [Int])] = [
            (0, serial, state, [], traceEnabled ? [state] : [])
        ]
        while !queue.isEmpty && entries.count < maxActive {
            // Pop the minimum by the exact (cost, serial) total order the
            // previous per-iteration sort used, but in O(n) without an
            // O(n log n) sort and an O(n) removeFirst memmove: the serial
            // tiebreak makes the minimum unique, so the pop sequence (and
            // therefore the whole closure) is unchanged.
            var bestIndex = 0
            var index = 1
            while index < queue.count {
                let candidate = queue[index]
                let best = queue[bestIndex]
                if candidate.0 < best.0
                    || (candidate.0 == best.0 && candidate.1 < best.1) {
                    bestIndex = index
                }
                index += 1
            }
            let (cost, _, current, events, statePath) = queue[bestIndex]
            queue.swapAt(bestIndex, queue.count - 1)
            queue.removeLast()
            if !visited.insert(current).inserted { continue }
            entries.append(
                ClosureEntry(
                    state: current,
                    cost: cost,
                    events: events,
                    statePath: traceEnabled ? statePath : []
                )
            )
            for arc in graph.arcs(state: current)
                where arc.inputLabel == 0 {
                if visited.contains(arc.destination) { continue }
                let next = cost + arc.weight
                var nextEvents = events
                nextEvents.append(
                    ClosureEvent(label: 0, output: arc.outputLabel)
                )
                serial += 1
                queue.append((
                    next,
                    serial,
                    arc.destination,
                    nextEvents,
                    traceEnabled ? statePath + [arc.destination] : []
                ))
            }
        }
        closures[state] = entries
        return entries
    }

    // MARK: - Lattice rescoring (lattice-lm-rescore)

    /// Word id for an arc output label, using the same NnlmDecoderWord
    /// approximation as the search (wordmap text mapping / symbol table).
    private func rescoreWord(
        _ output: Int,
        map: AppleWordMap
    ) -> Int? {
        guard output > 0 else { return nil }
        // The rescoring stage maps the arc olabel with the SAME
        // NnlmDecoderWord::GetWordId as the first pass — the flat
        // symbolToWord table, OOV sentinel included.  Captured 0039 rescore
        // queries carry wordmap ids (公司 109041 -> 32252) and captured 0011
        // shows symbol 76116 一二线 -> word 1 (OOV): the ① query weight is
        // 17.3346 = -logp(1|[2,7523,7920]) + 12.0689, and every downstream
        // context carries the 1 (楼市 ctx [2,7523,7920,1] -> 7.0039).  The
        // canonical display-symbol mapping (1194 for 一二线) is NOT what the
        // runtime uses.
        let entry = output < map.symbolToWord.count
            ? Int(map.symbolToWord[output]) : 0
        return entry >= 1 ? entry : nil
    }

    private struct RescoreHyp {
        var cost: Float
        var firstCost: Float
        var history: HistoryNode?
        var bigG: Int
        var words: [Int]
        var lastLabel: Int
        var debugAC: Float = 0
        var debugGram: Float = 0
        var debugLM: Float = 0
        // Stage-1 w1 decomposition accumulators (captured-lattice study):
        // sumGraph = every link's stored graph weight, sumWordLM = the
        // first-pass LM weight of word links, sumGneg = the grammar arc
        // weight of word links, sumQNN = the rescore RNN score.
        var sumGraph: Float = 0
        var sumWordLM: Float = 0
        var sumGneg: Float = 0
        var sumQNN: Float = 0
        // Runtime rescored-lattice w1 accumulator (stored graph + stage
        // grammar + new RNN).  The runtime's nbest-1 selection ranks by w1
        // only; the acoustic w2 is kept but does not participate.
        var w1Cost: Float = 0
        // Acoustic (w2) accumulator at the rescoring am-scale, used by the
        // "full" ranking variants (w1 + w2, as the captured rescored lattice
        // stores w2 = am-scale * acoustic).
        var rankAc: Float = 0
        // Debug-only per-arc chain: (ilabel, olabel, graphCost, lmCost,
        // acousticCost, bigGWeight, qnnTerm) in path order, mirroring the
        // runtime compact-lattice arcs for per-word w1 comparison.
        var debugLinks: [(Int, Int, Float, Float, Float, Float, Float, Float)]? = nil
    }

private struct FinalPath {
    let rescored: Float
    let first: Float
    // First-pass (w1+w2) of the variant's arcs only (graph incl the
    // folded first-pass LM + raw acoustic); the runtime's word
    // lattice keeps the variant minimizing this (tie-break w1 =
    // sumGraph), i.e. Kaldi LatticeWeight::Compare.
    let firstTotal: Float
    let w1: Float
    let acRaw: Float
    let text: String
    let tokens: [String]
    let debugLinks: [(Int, Int, Float, Float, Float, Float, Float, Float)]?
    let debugAC: Float
    let debugGram: Float
    let debugLM: Float
    let debugBigG: Int
    let debugEOS: Float
    let debugFinal1: Float
    let debugState: Int
    let words: [Int]
    let outputSymbols: [Int]
    let sumGraph: Float
    let sumWordLM: Float
    let sumGneg: Float
    let sumQNN: Float
    // PHONE_DET paths carry the recomputed ① w1
    // directly (word-lattice w1 + Σ s8 + s8_final);
    // the superset formula below stays the DP default.
    var stage1W1Direct: Float? = nil
    // Concatenated first-pass tid stream of the path (arc strings + the
    // final-state string) — the input of the realign re-segmentation scan.
    var tids: [Int]? = nil
    }

    private struct RescoreKey: Hashable, Comparable {
        let bigG: Int
        let words: [Int]

        // Stable ordering: Swift Dictionary iteration order is randomized per
        // process, and equal-cost relaxations must resolve the same way every
        // run (observed nondeterministic texts on aishell_0153/0160).
        static func < (lhs: RescoreKey, rhs: RescoreKey) -> Bool {
            if lhs.bigG != rhs.bigG { return lhs.bigG < rhs.bigG }
            return lhs.words.lexicographicallyPrecedes(rhs.words)
        }
    }

    /// Rescore the decoded token lattice with the rescoring LM
    /// (`lattice-lm-rescore`: QNN LM with the stage's context size and the
    /// stage's am-scale).  The lattice arcs keep their graph weights and
    /// acoustics; the first-pass LM term is replaced by the rescoring LM.
    func rescore(
        using lmModel: AppleQNNLM,
        amFactor: Float,
        contextSize: Int,
        firstPassBeam: Float = .infinity,
        realignTotalRows: Int? = nil,
        realignBeam: Float = 5
    ) throws -> String? {
        try rescoreWithTokens(
            using: lmModel,
            amFactor: amFactor,
            contextSize: contextSize,
            firstPassBeam: firstPassBeam,
            realignTotalRows: realignTotalRows,
            realignBeam: realignBeam
        )?.0
    }

    // MARK: - en_US ① rescore delta (NOTES §6.4 closure, 2026-11-23)

    // The runtime's ① output arc = input arc + s8 with NO subtraction at
    // 0x8f8284 (disassembly: fadd s0,s8,s10); the delta is produced by the
    // rescore DODF itself, which returns (rescore LM) − (first-pass LM)
    // per word.  Both sides share the A-side Backoff(Gneg), so the grammar
    // cancels and s8 = W_rescore − W_first where both W are
    // GetInterpolatedWeight replays over the lane pair (vccom, 1shot, RNN)
    // with the stage's λ.  Verified on en6: s8(my|BOS) = −0.0582852 =
    // W_rescore(5.328125) − W_first(5.386410), and the captured ①/⑤/⑥
    // streams in traces/cutoff-en-en6ra.jsonl.
    static let interpolateMixFloor: Float = -15.942_384_719_848_632_8

    // GetInterpolatedWeight replay (weightType 0, 0x18c940): push
    // v_i = −(λ'_i + w_i) in pair order (vccom, 1shot, RNN), skip terms
    // below the −15.9423847 floor, W = −(max + logf(Σ exp(v−max))).
    // nil components (lane without an arc) are pushed nowhere.
    private static func interpolateMixWeight(
        lambdas: [Float],
        values: [Float?]
    ) -> Float? {
        var pushed: [Float] = []
        pushed.reserveCapacity(values.count)
        for (index, value) in values.enumerated() {
            guard let value, index < lambdas.count else { continue }
            pushed.append(-(lambdas[index] + value))
        }
        guard var maxValue = pushed.first else { return nil }
        for value in pushed[1...] where value > maxValue {
            maxValue = value
        }
        var sum: Float = 0
        for value in pushed {
            let diff = value - maxValue
            if diff >= interpolateMixFloor {
                sum += exp(diff)
            }
        }
        guard sum > 0 else { return nil }
        return -(maxValue + log(sum))
    }

    // GetBestInterpWeights (0x5ed9a0) + InterpolateLmWeightEstimator
    // (ProcessOneSentence 0x5edc0c → CalculateSequenceScoresFromDeterministic
    // OnDemandFst 0x5efd9c → EstimateLinearWeights 0x5eccf4):
    //   - ShortestPath(n) over the ① input word lattice; the five best
    //     paths by LatticeWeight::Compare (total w1+w2, tie w1) are the
    //     estimator's sentences (en6 chains 0-4 in traces/cutoff-en-en6ra
    //     match the top-5 enumeration exactly).
    //   - Per lane the sentence score = −GetArc.weight chained over the
    //     words, with the last position minus FinalEos(state) (0x5efd9c:
    //     fneg per arc, fsub of the final; the negation turns costs into
    //     log-probabilities).
    //   - EM: A0 = float(1.0/double(nLanes)), eps = 0.0009765625,
    //     maxIter = 20; per token C[t][i] = A[i] + data[i][t] then
    //     D[t] = max + logf(Σ exp(·−max)) with the −15.9423847 floor; the
    //     M-step B[i] = LSE_t(C[t][i]) normalized by LSE_i(B); convergence
    //     when every |B[i]−A[i]| ≤ eps; out[i] = expf(A[i]).
    //   - The floor applies to all three LSEs, which is why the RNN lane's
    //     converged weight is exactly 1.0 when the other lanes fall below
    //     the floor (en6 λ=(7.86e-08, 7.69e-18, 1)).
    private func estimateRescoreInterpWeights(
        compact: PDFst,
        model: AppleQNNLM,
        nbest: Int
    ) throws -> [Float]? {
        let emDebug = appleASRCachedEnvironment["APPLE_ASR_EM_DEBUG"] != nil
        if lmGraphs.count < 3 {
            if emDebug { fputs("em nil lanes<3\n", stderr) }
            return nil
        }
        var paths = pdCompactPaths(compact)
        paths.sort {
            let lhs = $0.w1 + $0.w2
            let rhs = $1.w1 + $1.w2
            if lhs != rhs { return lhs < rhs }
            return $0.w1 < $1.w1
        }
        let selected = paths.prefix(nbest)
        if emDebug {
            fputs("em total=\(paths.count) nbest=\(nbest)\n", stderr)
        }
        // The runtime's EstimateLinearWeights runs on whatever ShortestPath
        // (n=nbest-size) returns; a 1-path lattice is still a valid 1-sentence
        // estimate (en_US en1: captured λ'=(65.993187, 49.8086319, 0)).
        // APPLE_ASR_EM_SINGLE_DISABLE restores the old >1 guard for A/B.
        let minSelect = appleASRCachedEnvironment[
            "APPLE_ASR_EM_SINGLE_DISABLE"] != nil ? 2 : 1
        guard selected.count >= minSelect else { return nil }

        let laneStarts = [
            lmGraphs[1].layout.startState,
            lmGraphs[2].layout.startState
        ]
        if emDebug {
            fputs("em sel=\(selected.count) "
                + "paths=\(selected.map { $0.words.count })\n", stderr)
        }
        var data: [[Float]] = [[], [], []]
        for (pathIndex, path) in selected.enumerated() {
            var states = laneStarts
            var history: [Int] = [2]
            var scores: [[Float]] = [[], [], []]
            var ok = true
            for (wordIndex, symbol) in path.words.enumerated() {
                for lane in 0...1 {
                    guard let arc = lmGraphs[lane + 1].deterministicArc(
                        state: states[lane],
                        label: symbol
                    ) else {
                        ok = false
                        if emDebug {
                            fputs("em nil laneArc path=\(pathIndex) "
                                + "pos=\(wordIndex) lane=\(lane) "
                                + "sym=\(symbol) state=\(states[lane])\n",
                                stderr)
                        }
                        break
                    }
                    scores[lane].append(-arc.weight)
                    states[lane] = arc.destination
                }
                if !ok { break }
                guard let word = rescoreWord(symbol, map: model.wordMap)
                else {
                    ok = false
                    if emDebug {
                        fputs("em nil wordMap path=\(pathIndex) "
                            + "pos=\(wordIndex) sym=\(symbol)\n", stderr)
                    }
                    break
                }
                let oovBias: Float = word == 1 ? model.wordMap.oovBias : 0
                let logp = try model.score(context: history, word: word)
                guard logp.isFinite else {
                    ok = false
                    if emDebug {
                        fputs("em nil logp path=\(pathIndex) "
                            + "pos=\(wordIndex) word=\(word)\n", stderr)
                    }
                    break
                }
                scores[2].append(logp - oovBias)
                history.append(word)
            }
            guard ok else { return nil }
            // FinalEos folds into the last position (0x5efed0: fsub).
            for lane in 0...1 {
                guard let final = backoffFinal(
                    lmGraphs[lane + 1],
                    state: states[lane]
                ) else {
                    if emDebug {
                        fputs("em nil laneFinal path=\(pathIndex) "
                            + "lane=\(lane)\n", stderr)
                    }
                    return nil
                }
                scores[lane][scores[lane].count - 1] -= final
            }
            let eosSymbol = model.wordMap.symbolID("</s>")
            let eosWord = eosSymbol.flatMap { symbol in
                symbol < model.wordMap.symbolToWord.count
                    ? Int(model.wordMap.symbolToWord[symbol]) : nil
            } ?? 2
            let eosLogp = try model.score(context: history, word: eosWord)
            guard eosLogp.isFinite else { return nil }
            let lastIndex = scores[2].count - 1
            scores[2][lastIndex] -= -eosLogp
            for lane in 0...2 {
                data[lane].append(contentsOf: scores[lane])
            }
        }
        let count = data[0].count
        for lane in 1...2 where data[lane].count != count {
            return nil
        }

        let laneCount = 3
        var a = [Float](
            repeating: Float(1.0 / Double(laneCount)),
            count: laneCount
        )
        var b = [Float](repeating: 0, count: laneCount)
        let eps: Float = 0.000_976_5625
        for _ in 0..<20 {
            // E-step: C[t][i] = A[i] + data[i][t], D[t] = LSE, C −= D.
            var c: [[Float]] = []
            c.reserveCapacity(count)
            for t in 0..<count {
                var pushed: [Float] = []
                pushed.reserveCapacity(laneCount)
                for lane in 0..<laneCount {
                    pushed.append(a[lane] + data[lane][t])
                }
                var maxValue = pushed[0]
                for value in pushed[1...] where value > maxValue {
                    maxValue = value
                }
                var sum: Float = 0
                for value in pushed {
                    let diff = value - maxValue
                    if diff >= Self.interpolateMixFloor {
                        sum += exp(diff)
                    }
                }
                let d = maxValue + log(sum)
                c.append(pushed.map { $0 - d })
            }
            // M-step: B[i] = LSE_t(C[t][i]).
            for lane in 0..<laneCount {
                var maxValue2 = c[0][lane]
                for t in 1..<count where c[t][lane] > maxValue2 {
                    maxValue2 = c[t][lane]
                }
                var sum2: Float = 0
                for t in 0..<count {
                    let diff = c[t][lane] - maxValue2
                    if diff >= Self.interpolateMixFloor {
                        sum2 += exp(diff)
                    }
                }
                b[lane] = maxValue2 + log(sum2)
            }
            // Normalize B by LSE_i(B) and check convergence against the
            // pre-update A (0x5ed1d0: fabd vs eps before the swap).
            var maxValue3 = b[0]
            for value in b[1...] where value > maxValue3 {
                maxValue3 = value
            }
            var sum3: Float = 0
            for value in b {
                let diff = value - maxValue3
                if diff >= Self.interpolateMixFloor {
                    sum3 += exp(diff)
                }
            }
            let norm = maxValue3 + log(sum3)
            var converged = true
            for lane in 0..<laneCount {
                let updated = b[lane] - norm
                if abs(updated - a[lane]) > eps {
                    converged = false
                }
                b[lane] = updated
            }
            swap(&a, &b)
            if !converged { continue }
            break
        }
        return a.map { exp($0) }
    }

    func rescoreWithTokens(
        using lmModel: AppleQNNLM,
        amFactor: Float,
        contextSize: Int,
        firstPassBeam: Float = .infinity,
        stageGrammar: [QuantizedFST]? = nil,
        realigner: AppleFusionRealigner? = nil,
        tokenLogits: [[Float]]? = nil,
        realignTotalRows: Int? = nil,
        realignBeam: Float = 5
    ) throws -> (String, [String])? {
        let rescoreStartedAt = ProcessInfo.processInfo.systemUptime
        defer {
            timing["rescore_total", default: 0] +=
                ProcessInfo.processInfo.systemUptime - rescoreStartedAt
        }
        let frames = latticeFrames
        guard let first = frames.first else { return nil }
        var membership: [ObjectIdentifier: Int] = [:]
        // Stable per-token ordering (debugIds are assigned deterministically
        // by the first-pass insertion order; dictionary order is randomized).
        var tokenOrder: [ObjectIdentifier: Int] = [:]
        var orderSerial = 0
        for (index, frame) in frames.enumerated() {
            for token in frame.tokensByKey.values
                .sorted(by: { $0.debugId < $1.debugId }) {
                membership[ObjectIdentifier(token)] = index
                tokenState[ObjectIdentifier(token)] = token.hypothesis.state
                tokenOrder[ObjectIdentifier(token)] = orderSerial
                orderSerial += 1
            }
        }
        var rescoreDebugCount = 0
        var rescoreWordLinks = 0
        var rescoreWords = Set<Int>()
        // Dictionary order is randomized per process; the starting token of
        // the rescoring enumeration must be chosen deterministically or
        // near-ties resolve differently between runs (observed 0039 flipping
        // 全面的/全面地 on identical inputs).
        let orderedFirstTokens = first.tokensByKey.values
            .sorted { $0.debugId < $1.debugId }
        let startHypothesis = orderedFirstTokens.first {
            $0.hypothesis.state == graph.layout.startState
                && $0.hypothesis.lmGraphState.second == 0
                && $0.hypothesis.lmState.lm1 == 2
        } ?? orderedFirstTokens.first
        guard let start = startHypothesis else { return nil }

        // The runtime rescoring runs on the compact lattice pruned at the
        // stage's lattice-beam (5): tokens whose first-pass cost exceeds
        // best+beam never reach the rescoring LM.  Restrict the rescore
        // candidate set identically (env-gated until validated).
        // Default: Kaldi PruneForwardLinks/PruneForwardLinksFinal port
        // (beam 5.0, delta 0.5, extra-cost clamping) verified against the
        // captured decoder member [this+0xc0]=5.0 and the 0.5 argument.
        // APPLE_ASR_RESCORE_LATTICE_PRUNE=0 disables it.
        // Default 3 keeps the measured 177/200 baseline; 1 is the literal
        // DeleteTokens reading (fixes 0039 but flips other near-ties).
        let pruneMode = appleASRCachedEnvironment[
            "APPLE_ASR_RESCORE_LATTICE_PRUNE"
        ] ?? "3"
        var extraCost: [ObjectIdentifier: Float] = [:]
        var bestFinalCost = Float.infinity
        var firstPassBest = Float.infinity
        if pruneMode == "1" {
            for frame in frames {
                for token in frame.tokensByKey.values {
                    firstPassBest = min(firstPassBest,
                                        token.hypothesis.cost)
                }
            }
        }
        if pruneMode == "2" {
            // Reverse DP: best remaining cost from every token to a final
            // state (Kaldi's extra-cost), then GetRawLattice/PruneForwardLinks
            // gate each link by total cost within the lattice beam.
            for frame in frames {
                for token in frame.tokensByKey.values {
                    firstPassBest = min(firstPassBest,
                                        token.hypothesis.cost)
                }
            }
            for frameIndex in stride(from: frames.count - 1, through: 0,
                                     by: -1) {
                let frame = frames[frameIndex]
                for token in frame.tokensByKey.values {
                    var best: Float = .infinity
                    if frameIndex == frames.count - 1,
                       let final = finalClosure(token.hypothesis.state) {
                        best = final.1
                    }
                    for link in token.links {
                        guard let targetExtra = extraCost[
                            ObjectIdentifier(link.target)
                        ] else { continue }
                        let cost = link.acousticCost + link.graphCost
                            + targetExtra
                        if cost < best { best = cost }
                    }
                    if best.isFinite {
                        extraCost[ObjectIdentifier(token)] = best
                    }
                }
            }
            for token in frames[frames.count - 1].tokensByKey.values {
                guard let extra = extraCost[ObjectIdentifier(token)]
                else { continue }
                let total = token.hypothesis.cost + extra
                if total < bestFinalCost { bestFinalCost = total }
            }
        }
        if pruneMode == "3" {
            // Kaldi PruneForwardLinks/PruneForwardLinksFinal (captured args:
            // beam = decoder[+0xc0] = 5.0, delta = 0.5):
            //   link_extra = extra[next] + (tok.cost + link.acoustic
            //                + link.graph - next.cost)
            //   extra[s]   = min(final_weight, min over links link_extra)
            //   prune the link when link_extra > beam (before the >=0 clamp
            //   used for the min).
            let beam = firstPassBeam
            // The final raw-lattice prune reuses the extra costs that the
            // decode-time PruneForwardLinks sweeps converged to
            // (token.extraCost).  The runtime's PruneActiveTokensFinal ends
            // with a delta=0 PruneForwardLinks sweep over every frame, which
            // operates on exactly those per-token extras; rebuilding a fresh
            // frame-map DP instead loses the extras of tokens that
            // PruneTokensForFrame removed from the per-frame hash but that
            // remain live link targets (LibriSpeech 2094: the name arc's
            // targets went +inf and the arc was dropped).
            // APPLE_ASR_FINAL_FRESH_DP restores the old from-scratch DP.
            let finalTokExtra = appleASRCachedEnvironment[
                "APPLE_ASR_FINAL_FRESH_DP"
            ] == nil
            // The runtime's PruneForwardLinksFinal walks the token graph
            // through the forward links (the tokens stay alive as link
            // targets even after PruneTokensForFrame drops them from the
            // per-frame hash).  Restricting the DP to the frame maps severs
            // those chains and turns a reachable suffix into +inf (LibriSpeech
            // 2094: the "name" arc's targets).  APPLE_ASR_DP_REACH=1 walks the
            // link closure; otherwise keep the frame-map-only sweep.
            let dpReach = appleASRCachedEnvironment["APPLE_ASR_DP_REACH"]
                != nil
            var nodeTokens: [DecoderToken] = []
            var nodeIsLast = Set<ObjectIdentifier>()
            if dpReach {
                var seen = Set<ObjectIdentifier>()
                for frameIndex in stride(from: frames.count - 1,
                                         through: 0, by: -1) {
                    for token in frames[frameIndex].tokensByKey.values
                    where seen.insert(ObjectIdentifier(token)).inserted {
                        nodeTokens.append(token)
                        if frameIndex == frames.count - 1 {
                            nodeIsLast.insert(ObjectIdentifier(token))
                        }
                    }
                }
                var head = 0
                while head < nodeTokens.count {
                    let token = nodeTokens[head]
                    head += 1
                    for link in token.links {
                        let id = ObjectIdentifier(link.target)
                        if seen.insert(id).inserted {
                            nodeTokens.append(link.target)
                        }
                    }
                }
            } else {
                for frameIndex in stride(from: frames.count - 1,
                                         through: 0, by: -1) {
                    for token in frames[frameIndex].tokensByKey.values {
                        nodeTokens.append(token)
                        if frameIndex == frames.count - 1 {
                            nodeIsLast.insert(ObjectIdentifier(token))
                        }
                    }
                }
            }
            func evaluate(_ token: DecoderToken,
                          lastFrameToken: Bool) throws {
                var best: Float = .infinity
                if lastFrameToken,
                   let final = finalClosure(token.hypothesis.state) {
                    // PruneForwardLinksFinal adds the composed LM's
                    // Final(lm_state) to the graph final weight.  The
                    // composed LM is Compose(Backoff(Gneg), RNN), so
                    // Final = Gneg backoff-final + RNN </s> score;
                    // captured weights for 0024 (-2.4) match that sum.
                    // Env-gated (APPLE_ASR_NO_LM_FINAL) while its text
                    // effect is being measured.
                    var lmFinal: Float = 0
                    if lmFinalEnabled {
                        lmFinal = try composeFinalCost(
                            graphState:
                                token.hypothesis.lmGraphState.first,
                            context: token.hypothesis.lmState.history
                        )
                        if rescoreDebugEnabled, lmFinalLogged < 5 {
                            lmFinalLogged += 1
                            fputs("lmfinal cost=\(lmFinal) "
                                + "ctx=\(contextWords(token.hypothesis.lmState).suffix(3))\n",
                                stderr)
                        }
                    }
                    best = final.1 + lmFinal
                }
                for link in token.links {
                    guard let targetExtra = extraCost[
                        ObjectIdentifier(link.target)
                    ] else { continue }
                    // Same runtime association as the link test
                    // (0x3f1930-0x3f1948): graph [+0x10] before
                    // acoustic [+0xc]: ((tokcost+graph)+acoustic)
                    // - targetcost, then + targetExtra.
                    let e = targetExtra
                        + (token.hypothesis.cost
                            + link.graphCost + link.acousticCost
                            - link.target.hypothesis.cost)
                    // 0x3f1990: the link is deleted when
                    // link_extra > decoder[+0xc0] (beam) and a deleted
                    // link does not contribute to the token's extra
                    // (the min at 0x3f1a28 runs only on survivors).
                    if e > beam { continue }
                    // PruneForwardLinks clamps negative link extras
                    // to 0 before folding them into the token minimum
                    // (0x3f19d4-0x3f1a28); the prune test itself uses
                    // the unclamped value.
                    let clamped = max(0, e)
                    if clamped < best { best = clamped }
                }
                // PruneForwardLinksFinal clamps a token's extra cost
                // to +inf when its best exceeds the lattice beam
                // (0x3f1638-0x3f1640: fcsel s0, s11(inf), s14, gt),
                // and that inf propagates backwards through the DP.
                let clampedBest = (best.isFinite
                    && best <= firstPassBeam)
                    ? best : Float.infinity
                let current = extraCost[ObjectIdentifier(token)]
                    ?? .infinity
                if clampedBest.isFinite != current.isFinite
                    || abs(clampedBest - current) > 0.5 {
                    changed = true
                    extraCost[ObjectIdentifier(token)] = clampedBest
                }
            }
            var changed = true
            if !finalTokExtra {
                while changed {
                    changed = false
                    for token in nodeTokens {
                        try evaluate(token, lastFrameToken: nodeIsLast
                            .contains(ObjectIdentifier(token)))
                    }
                }
            } else {
                // Seed the extras from the decode-time per-token values.
                for token in nodeTokens {
                    extraCost[ObjectIdentifier(token)] = token.extraCost
                }
            }
        }
        if pruneMode == "3", rescoreDebugEnabled {
            var allTokens = 0
            var missingTargets = 0
            var deadTokens = Set<ObjectIdentifier>()
            for frame in frames {
                for token in frame.tokensByKey.values {
                    allTokens += 1
                    for link in token.links
                    where extraCost[ObjectIdentifier(link.target)] == nil {
                        missingTargets += 1
                        deadTokens.insert(ObjectIdentifier(link.target))
                    }
                }
            }
            fputs("dprune tokens=\(allTokens) extraKeys=\(extraCost.count) "
                + "linkTargetsMissing=\(missingTargets) "
                + "distinctMissing=\(deadTokens.count)\n", stderr)
            if let dbgLabel = appleASRCachedEnvironment["APPLE_ASR_DP_DEBUG"]
                .flatMap({ Int($0) }) {
                var visited = Set<ObjectIdentifier>()
                var printed = 0
                func walk(_ token: DecoderToken, _ depth: Int) {
                    printed += 1
                    guard printed < 3000 else { return }
                    guard depth < 300,
                          visited.insert(ObjectIdentifier(token)).inserted
                    else { return }
                    let ex = extraCost[ObjectIdentifier(token)]
                    fputs("dpd \(depth) cost=\(token.hypothesis.cost) "
                        + "state=\(token.hypothesis.state) "
                        + "lm=\(token.hypothesis.lmGraphState.first)/"
                        + "\(token.hypothesis.lmGraphState.second) "
                        + "surv=\(token.survived) "
                        + "extra=\(ex.map(String.init(describing:)) ?? "nil") "
                        + "nlinks=\(token.links.count)\n", stderr)
                    for link in token.links {
                        let te = extraCost[ObjectIdentifier(link.target)]
                        let e = te.map { $0 + (token.hypothesis.cost
                            + link.graphCost + link.acousticCost
                            - link.target.hypothesis.cost) }
                        fputs("dpdl \(depth) il=\(link.inputLabel) "
                            + "ol=\(link.outputLabel) gr=\(link.graphCost) "
                            + "ac=\(link.acousticCost) "
                            + "te=\(te.map(String.init(describing:)) ?? "nil") "
                            + "e=\(e.map(String.init(describing:)) ?? "nil") "
                            + "tstate=\(link.target.hypothesis.state) "
                            + "tsurv=\(link.target.survived)\n", stderr)
                        walk(link.target, depth + 1)
                    }
                }
                for frame in frames {
                    for token in frame.tokensByKey.values {
                        for link in token.links
                        where link.outputLabel == dbgLabel {
                            walk(link.target, 0)
                        }
                    }
                }
            }
            var finite = 0
            var total = 0
            var finalTokens = 0
            for token in frames[frames.count - 1].tokensByKey.values {
                total += 1
                if extraCost[ObjectIdentifier(token)]?.isFinite == true {
                    finite += 1
                }
                if finalClosure(token.hypothesis.state) != nil {
                    finalTokens += 1
                }
            }
            fputs("prunestats last=\(total) finiteExtra=\(finite) "
                + "finalTokens=\(finalTokens) frames=\(frames.count)\n",
                stderr)
            var shown = 0
            for token in frames[frames.count - 1].tokensByKey.values
                .sorted(by: { $0.debugId < $1.debugId }) {
                if shown >= 30 { break }
                shown += 1
                let extra = extraCost[ObjectIdentifier(token)]
                    ?? .infinity
                fputs("pex state=\(token.hypothesis.state) "
                    + "lm=\(token.hypothesis.lmGraphState.first)/"
                    + "\(token.hypothesis.lmGraphState.second) "
                    + "cost=\(token.hypothesis.cost) extra=\(extra)\n",
                    stderr)
            }
        }
        func latticeKept(_ token: DecoderToken) -> Bool {
            if pruneMode == "1" {
                return token.hypothesis.cost <= firstPassBest + firstPassBeam
            }
            return true
        }
        let pruneMarginDebugEnabled = appleASRCachedEnvironment[
            "APPLE_ASR_PRUNE_MARGIN"] != nil
        let linkDebugLabel = appleASRCachedEnvironment["APPLE_ASR_LINK_DEBUG"]
            .flatMap { Int($0) }
        func linkKept(_ token: DecoderToken,
                      _ link: DecoderForwardLink) -> Bool {
            if let linkDebugLabel, link.outputLabel == linkDebugLabel {
                let te = extraCost[ObjectIdentifier(link.target)]
                let ee = te.map { $0 + (token.hypothesis.cost + link.graphCost
                    + link.acousticCost - link.target.hypothesis.cost) }
                var member = "no"
                for fr in frames
                where fr.tokensByKey.values.contains(where: {
                    $0 === link.target }) {
                    member = "yes"; break
                }
                var tlinks = ""
                for tl in link.target.links {
                    let tie = extraCost[ObjectIdentifier(tl.target)]
                    var tin = "no"
                    for fr in frames
                    where fr.tokensByKey.values.contains(where: {
                        $0 === tl.target }) {
                        tin = "yes"; break
                    }
                    tlinks += "[il=\(tl.inputLabel) ol=\(tl.outputLabel) "
                        + "gr=\(tl.graphCost) ac=\(tl.acousticCost) "
                        + "surv=\(tl.target.survived) inmap=\(tin) "
                        + "tc=\(tl.target.hypothesis.cost) "
                        + "te=\(tie.map(String.init(describing:)) ?? "nil")]"
                }
                fputs("ldbg ol=\(link.outputLabel) il=\(link.inputLabel) "
                    + "survived=\(link.target.survived) member=\(member) "
                    + "tgtstate=\(link.target.hypothesis.state) "
                    + "tlinks=\(link.target.links.count) "
                    + "tokcost=\(token.hypothesis.cost) "
                    + "tgtcost=\(link.target.hypothesis.cost) "
                    + "gr=\(link.graphCost) ac=\(link.acousticCost) "
                    + "extra=\(te.map(String.init(describing:)) ?? "nil") "
                    + "e=\(ee.map(String.init(describing:)) ?? "nil") "
                    + "tchild=\(tlinks)\n",
                    stderr)
            }
            // DeleteTokens removes cut-off targets from the runtime list, so
            // their arcs never enter the raw lattice.
            if !rescoreAllLinks, !link.target.survived { return false }
            if pruneMode == "3" {
                guard let targetExtra = extraCost[
                    ObjectIdentifier(link.target)
                ] else { return false }
                // Runtime PruneForwardLinks (0x3f1930-0x3f1948): link struct
                // field [+0x10]=graph, [+0xc]=acoustic; the extra is
                //   s0 = (tokcost + graph); s0 = s0 + acoustic;
                //   s0 = s0 - targetcost; s9 = targetExtra + s0
                // i.e. graph BEFORE acoustic.  Local added acoustic first,
                // a different float association that flips this ~ulp
                // cancellation at the beam boundary (LibriSpeech 2094 name).
                let e = targetExtra
                    + (token.hypothesis.cost
                        + link.graphCost + link.acousticCost
                        - link.target.hypothesis.cost)
                if pruneMarginDebugEnabled,
                   e > firstPassBeam - 1, e < firstPassBeam + 1 {
                    fputs("pmargin ol=\(link.outputLabel) "
                        + "e=\(e) beam=\(firstPassBeam) "
                        + "extra=\(targetExtra) "
                        + "tokcost=\(token.hypothesis.cost) "
                        + "tgtcost=\(link.target.hypothesis.cost) "
                        + "gr=\(link.graphCost) ac=\(link.acousticCost) "
                        + "survived=\(link.target.survived)\n",
                        stderr)
                }
                return e <= firstPassBeam
            }
            if pruneMode != "2" { return true }
            guard let targetExtra = extraCost[ObjectIdentifier(link.target)]
            else { return true }
            let total = token.hypothesis.cost
                + link.acousticCost + link.graphCost + targetExtra
            return total <= bestFinalCost + firstPassBeam
        }
        let qnnWeightDefault = Float(
            appleASRCachedEnvironment["APPLE_ASR_RESCORE_QNNW"] ?? ""
        ) ?? 1.0
        // Captured rescore-LM contexts length 5 have no BOS (e.g.
        // [865,75521,248,6051,41]); the rescoring word history starts empty.
        let initialWords: [Int] = appleASRCachedEnvironment[
            "APPLE_ASR_RESCORE_NO_BOS"
        ] != nil ? [] : [2]
        // WORD-LATTICE DETERMINIZE (NOTES §3.11; default since the
        // 2026-11-22 certification: eval/pd1.jsonl 200/200 with the
        // determinize path, bit-exact port vs tools/phone_det.py).
        // APPLE_ASR_PHONE_DET=0 restores the superset variant rule.
        let phoneDetEnabled = appleASRCachedEnvironment[
            "APPLE_ASR_PHONE_DET"] != "0"
        var paths: [FinalPath] = []
        // GetBestInterpWeights EM estimate (λ' form) for the rescore mix —
        // filled by the PHONE_DET branch, consumed by ① AND the stage-3 ⑥
        // loop (both DODFs share the mix semantics; see the hoist note at
        // the rescoreMixLambdas assignment).
        var rescoreMixLambdas: [Float]? = nil
        if phoneDetEnabled, let firstPassLM = lm {
            let phoneDetStartedAt = ProcessInfo.processInfo.systemUptime
            // Raw lattice = GetRawLattice content: surviving tokens as
            // states (edge frames keep every token), prune-mode links as
            // arcs, last-frame finals = TLG.Final + Gneg.Final +
            // QNN</s>(suffix4) (§3.2: the TLG/Gneg terms cancel, so the
            // numeric value is QNN</s> alone, e.g. 0039's 0.421875).
            var tokenToState: [ObjectIdentifier: Int] = [:]
            var orderedTokens: [DecoderToken] = []
            let raw = PDFst()
            for (frameIndex, frame) in frames.enumerated() {
                let isEdge = frameIndex == 0
                    || frameIndex == frames.count - 1
                for token in frame.tokensByKey.values
                    .sorted(by: { $0.debugId < $1.debugId })
                where (isEdge || token.survived) && latticeKept(token) {
                    tokenToState[ObjectIdentifier(token)] = raw.addState()
                    orderedTokens.append(token)
                }
            }
            for (index, token) in orderedTokens.enumerated() {
                for link in token.links {
                    guard let next = tokenToState[
                        ObjectIdentifier(link.target)
                    ] else { continue }
                    guard linkKept(token, link) else { continue }
                    raw.addArc(index, PDArc(
                        ilabel: link.inputLabel,
                        olabel: link.outputLabel,
                        weight: PDWeight.lattice(
                            link.graphCost, link.acousticCost),
                        nextstate: next))
                }
            }
            for token in frames[frames.count - 1].tokensByKey.values
                .sorted(by: { $0.debugId < $1.debugId }) {
                guard let stateId = tokenToState[ObjectIdentifier(token)]
                else { continue }
                guard let final = finalClosure(token.hypothesis.state)
                else { continue }
                var lmFinal: Float = 0
                if lmFinalEnabled {
                    lmFinal = try composeFinalCost(
                        graphState: token.hypothesis.lmGraphState.first,
                        context: token.hypothesis.lmState.history
                    )
                }
                raw.setFinal(
                    stateId, PDWeight.lattice(final.1 + lmFinal, 0))
            }
            if let startState = tokenToState[ObjectIdentifier(start)] {
                raw.setStart(startState)
            }
            // The determinize beam is the word-lattice determinize config
            // ([cfg+0x10] = 5.0); the w2 rescale is the stage's
            // am-scale/decodable-scale ratio (3/2, i.e. amFactor).
            let phoneDetBeam = appleASRCachedEnvironment[
                "APPLE_ASR_PHONE_DET_BEAM"
            ].flatMap { Double($0) } ?? 5.0
            let compact = runPhoneDetPipeline(
                raw: raw, beam: phoneDetBeam, w2Scale: amFactor)
            if let dumpPath = appleASRCachedEnvironment[
                "APPLE_ASR_PHONE_DET_DUMP"], !dumpPath.isEmpty {
                try? pdDumpCompactLattice(compact).write(
                    to: URL(fileURLWithPath: dumpPath),
                    atomically: true, encoding: .utf8)
            }
            if appleASRCachedEnvironment["APPLE_ASR_RAW_PATHS"] != nil {
                for rawPath in pdCompactPaths(raw) {
                    let fives = rawPath.words.filter { $0 == 625395 }.count
                    fputs("rawpath fives=\(fives) w1=\(rawPath.w1) "
                        + "w2=\(rawPath.w2) syms=\(rawPath.words)\n", stderr)
                }
            }
            // ① semantics per path (§3.3): output arc = input arc + s8
            // with s8 = QNN(suffix8) − QNN(suffix4) per word for zh (the
            // grammar cancels).  en_US (§6.4 closure, 2026-11-23): the
            // runtime's rescore DODF returns the difference of the two
            // full mixes — s8 = W_rescore − W_first — where W_first is the
            // first-pass interpolation replay (vccom@0.01, 1shot@0.05,
            // RNN4@0.94 with the first-pass presence rules) and W_rescore
            // uses the same lanes with the GetBestInterpWeights-estimated
            // λ (traces/cutoff-en-en6ra.jsonl: s8(my|BOS) = −0.0582852).
            // The final swaps the two mixes' </s> terms the same way.
            // stage-1 w1 = w1 + Σs8 + s8_final; the acoustic side keeps the
            // determinized w2 (already ×amFactor).
            // (Hoisted to function scope: the stage-3 ⑥ loop reuses the EM
            // lambdas — the ⑥ DODF is the SAME interpolate mix as ①'s
            // W_rescore side, NOT the raw RNN; enstress4 capture: per-word
            // lm = RNN8 + λ'_rnn (0.0615, EM λ_rnn=0.94) with vccom-lane
            // dips on that#1/that#3, en6's λ=(0,0,1) had masked this.)
            rescoreMixLambdas = nil
            let firstPassMixLambdas: [Float]? = bigGMixEnabled
                ? [
                    Float(-log(Double(lmGraphWeights[1]))),
                    Float(-log(Double(lmGraphWeights[2]))),
                    Float(-log(Double(lmWeight))),
                ]
                : nil
            if bigGMixEnabled {
                rescoreMixLambdas = try estimateRescoreInterpWeights(
                    compact: compact,
                    model: lmModel,
                    nbest: 5
                )?.map { Float(-log(Double($0))) }
                if rescoreMixLambdas == nil {
                    // GetBestInterpWeights degenerate fallback: single
                    // RNN lane at full weight (matches the estimator's
                    // converged shape for every captured EN utterance).
                    rescoreMixLambdas = [
                        Float(-log(Double(1.0e-8))),
                        Float(-log(Double(1.0e-30))),
                        0,
                    ]
                }
                if rescoreDebugEnabled {
                    fputs("rescore-λ first="
                        + firstPassMixLambdas!.map {
                            String(format: "%.9g", $0)
                        }.joined(separator: ",")
                        + " rescore="
                        + rescoreMixLambdas!.map {
                            String(format: "%.9g", $0)
                        }.joined(separator: ",") + "\n", stderr)
                }
            }
            for detPath in pdCompactPaths(compact) {
                var valid = true
                var s8: Float = 0
                var sumQNN8: Float = 0
                var history = initialWords
                var mappedWords: [Int] = []
                var laneVccom = lmGraphs.count >= 2
                    ? lmGraphs[1].layout.startState : -1
                var laneOneShot = lmGraphs.count >= 3
                    ? lmGraphs[2].layout.startState : -1
                var laneGneg = lmGraphs.first?.layout.startState ?? -1
                mappedWords.reserveCapacity(detPath.words.count)
                for symbol in detPath.words where symbol != 0 {
                    // Unmappable symbols fail the ① rescore the same way
                    // the superset DP drops the link (arc rejected).
                    guard let word = rescoreWord(
                        symbol, map: lmModel.wordMap
                    ) else {
                        valid = false
                        break
                    }
                    let oovBias: Float = word == 1
                        ? lmModel.wordMap.oovBias : 0
                    let logp8 = try lmModel.score(
                        context: Array(history.suffix(contextSize)),
                        word: word)
                    guard logp8.isFinite else {
                        valid = false
                        break
                    }
                    if bigGMixEnabled {
                        let vccomArc = laneVccom >= 0
                            ? lmGraphs[1].deterministicArc(
                                state: laneVccom, label: symbol) : nil
                        let oneShotArc = laneOneShot >= 0
                            ? lmGraphs[2].deterministicArc(
                                state: laneOneShot, label: symbol) : nil
                        let gnegArc = laneGneg >= 0
                            ? lmGraphs[0].deterministicArc(
                                state: laneGneg, label: symbol) : nil
                        let isPiece = symbol < isPieceByOutput.count
                            && isPieceByOutput[symbol]
                        // Rescore side: the raw RNN lane (the interpolate's
                        // main component, no grammar gating; pieces score
                        // through the OOV path like zh's rescore).
                        let rnn8 = -logp8 + oovBias
                        // First-pass side: the composed main component is
                        // absent when the grammar has no arc or the label
                        // is a piece (§3.14 presence rules).
                        var rnn4: Float? = nil
                        if !isPiece, gnegArc != nil {
                            let logp4 = try firstPassLM.score(
                                context: history, word: word)
                            if logp4.isFinite {
                                rnn4 = -logp4 + oovBias
                            }
                        }
                        guard
                            let wRescore = Self.interpolateMixWeight(
                                lambdas: rescoreMixLambdas!,
                                values: [
                                    vccomArc?.weight,
                                    oneShotArc?.weight,
                                    rnn8,
                                ]),
                            let wFirst = Self.interpolateMixWeight(
                                lambdas: firstPassMixLambdas!,
                                values: [
                                    vccomArc?.weight,
                                    oneShotArc?.weight,
                                    rnn4,
                                ])
                        else {
                            valid = false
                            break
                        }
                        s8 += wRescore - wFirst
                        sumQNN8 += rnn8
                        // The side without an arc keeps its state.
                        laneVccom = vccomArc?.destination ?? laneVccom
                        laneOneShot = oneShotArc?.destination
                            ?? laneOneShot
                        laneGneg = gnegArc?.destination ?? laneGneg
                    } else {
                        // The first-pass QNN component embedded in the word
                        // lattice's w1, recomputed with the first-pass model
                        // (its score() slices the history to its own window).
                        let logp4 = try firstPassLM.score(
                            context: history, word: word)
                        guard logp4.isFinite else {
                            valid = false
                            break
                        }
                        let qnn8 = qnnWeightDefault * (-logp8 + oovBias)
                        let qnn4 = qnnWeightDefault * (-logp4 + oovBias)
                        s8 += qnn8 - qnn4
                        sumQNN8 += qnn8
                    }
                    history.append(word)
                    if history.count > 32 {
                        history.removeFirst(history.count - 32)
                    }
                    mappedWords.append(word)
                }
                guard valid else { continue }
                var eos8: Float = 0
                var s8Final: Float = 0
                if lmFinalEnabled {
                    let eosSymbol = lmModel.wordMap.symbolID("</s>")
                    let eosWord = eosSymbol.flatMap { symbol in
                        symbol < lmModel.wordMap.symbolToWord.count
                            ? Int(lmModel.wordMap.symbolToWord[symbol])
                            : nil
                    } ?? 2
                    if bigGMixEnabled {
                        // The ① output final = the rescore mix over the
                        // lanes' FinalEos values (captured en6: input
                        // 1.704898 + delta → output 1.7109375); the input
                        // final carries the first-pass mix, so the delta
                        // is the difference of the two mixes.
                        let vccomFinal = backoffFinal(
                            lmGraphs[1], state: laneVccom)
                        let oneFinal = backoffFinal(
                            lmGraphs[2], state: laneOneShot)
                        let gnegFinal = backoffFinal(
                            lmGraphs[0], state: laneGneg)
                        let logp8 = try lmModel.score(
                            context: Array(history.suffix(contextSize)),
                            word: eosWord)
                        guard logp8.isFinite else {
                            continue
                        }
                        let rnn8Eos = -logp8
                        var rnn4Eos: Float? = nil
                        if gnegFinal != nil {
                            let logp4 = try firstPassLM.score(
                                context: history, word: eosWord)
                            if logp4.isFinite {
                                rnn4Eos = -logp4
                            }
                        }
                        guard
                            let wRescoreEos = Self.interpolateMixWeight(
                                lambdas: rescoreMixLambdas!,
                                values: [vccomFinal, oneFinal, rnn8Eos]),
                            let wFirstEos = Self.interpolateMixWeight(
                                lambdas: firstPassMixLambdas!,
                                values: [vccomFinal, oneFinal, rnn4Eos])
                        else {
                            continue
                        }
                        eos8 = wRescoreEos
                        s8Final = wRescoreEos - wFirstEos
                    } else {
                        let logp8 = try lmModel.score(
                            context: Array(history.suffix(contextSize)),
                            word: eosWord)
                        let logp4 = try firstPassLM.score(
                            context: history, word: eosWord)
                        eos8 = -lmWeight * logp8
                        s8Final = eos8 - (-lmWeight * logp4)
                    }
                }
                let stage1W1 = detPath.w1 + s8 + s8Final
                let outputSymbols = detPath.words.filter {
                    $0 > 0 && !classMarkers.contains($0)
                }
                paths.append(FinalPath(
                    rescored: stage1W1 + detPath.w2,
                    first: detPath.w1
                        + (amFactor != 0 ? detPath.w2 / amFactor : 0),
                    firstTotal: detPath.w1
                        + (amFactor != 0 ? detPath.w2 / amFactor : 0),
                    w1: stage1W1,
                    acRaw: detPath.w2,
                    text: renderOutputText(outputSymbols),
                    tokens: renderOutputTokens(outputSymbols),
                    debugLinks: nil,
                    debugAC: detPath.w2,
                    debugGram: 0,
                    debugLM: sumQNN8,
                    debugBigG: -1,
                    debugEOS: eos8,
                    debugFinal1: 0,
                    debugState: -1,
                    words: initialWords + mappedWords,
                    outputSymbols: outputSymbols,
                    sumGraph: detPath.w1,
                    sumWordLM: 0,
                    sumGneg: 0,
                    sumQNN: sumQNN8,
                    stage1W1Direct: stage1W1,
                    tids: detPath.tids))
                if rescoreDebugEnabled {
                    fputs("pdpath rescored=\(stage1W1 + detPath.w2) "
                        + "w1=\(stage1W1) w2=\(detPath.w2) s8=\(s8) "
                        + "text=[\(renderOutputText(outputSymbols))]"
                        + " symbols=\(outputSymbols)\n",
                        stderr)
                }
            }
            timing["phone_det", default: 0] +=
                ProcessInfo.processInfo.systemUptime - phoneDetStartedAt
        }
        if !phoneDetEnabled || lm == nil {
            var frameHyps: [[ObjectIdentifier: [RescoreKey: RescoreHyp]]] =
                Array(repeating: [:], count: frames.count)
            let useBigGDefault = appleASRCachedEnvironment[
                "APPLE_ASR_RESCORE_NO_BIGG"] == nil
            let initialBigG = stageGrammar.map { $0[0].layout.startState }
                ?? start.hypothesis.lmGraphState.first
            frameHyps[0][ObjectIdentifier(start)] = [
                RescoreKey(bigG: initialBigG,
                           words: initialWords): RescoreHyp(
                    cost: 0,
                    firstCost: 0,
                    history: nil,
                    bigG: initialBigG,
                    words: initialWords,
                    lastLabel: 0
                ),
            ]
            func relax(
                _ hyp: RescoreHyp,
                into table: inout [ObjectIdentifier:
                                    [RescoreKey: RescoreHyp]],
                token: DecoderToken,
                key: RescoreKey,
                cost: Float
            ) -> Bool {
                let id = ObjectIdentifier(token)
                // Keep the FIRST-PASS-best variant per (token, key): the runtime
                // rescores the determinized word lattice, which keeps one
                // alignment variant per word sequence chosen by min first-pass
                // (w1+w2) with a w1 tie-break (Kaldi LatticeWeight::Compare).
                // Evidence (gap-5, 2026-11-21): 0039 14/14 + 0011 9/9 word-
                // lattice paths equal the constrained min-(w1+w2) raw-lattice
                // variant (e.g. 0039 108540 全面地 keeps arcs 510->536, not
                // 510->537); rescore-cost relaxation picks the other variant and
                // shifts stage-1 by w1 +6.95 / w2 -8.53 (at beam scale).
                // (Nested subscripts mutate in place — copying the whole bucket
                // dictionary per relaxation dominated the rescore DP.)
                if let existing = table[id, default: [:]][key],
                   (existing.firstCost, existing.sumGraph)
                       <= (hyp.firstCost, hyp.sumGraph) {
                    return false
                }
                var updated = hyp
                updated.cost = cost
                table[id, default: [:]][key] = updated
                return true
            }

            for frameIndex in 0..<frames.count {
                // The frame's token list is fixed after the first pass (links
                // only point forward), so the filtered+sorted enumeration is
                // computed once per frame instead of once per fixpoint pass.
                let isEdge = frameIndex == 0
                    || frameIndex == frames.count - 1
                let frameTokens = frames[frameIndex].tokensByKey.values
                    .map { $0 }
                    .filter { isEdge || $0.survived }
                    .sorted { $0.debugId < $1.debugId }
                var changed = true
                while changed {
                    changed = false
                    for token in frameTokens {
                        guard latticeKept(token) else { continue }
                        guard let bucket = frameHyps[frameIndex][
                            ObjectIdentifier(token)
                        ] else { continue }
                        for (_, hyp) in bucket.sorted(by: {
                            $0.key < $1.key
                        }) {
                            // The runtime rescoring composes the LM onto the
                            // decoded lattice (RescoreCompactLatticeWithDeter
                            // ministicOnDemandFst), whose per-arc LM lives in the
                            // ArcInfo records rather than the graph component —
                            // so replacing our first-pass LM term is the faithful
                            // equivalent; additive is available for comparison.
                            let addLM = rescoreAddLM
                            let keepLM = rescoreKeepLM
                            let storedLM = rescoreStoredLM
                            for link in token.links
                            where linkKept(token, link) {
                                let baseCost = hyp.cost
                                    + amFactor * link.acousticCost
                                    + (storedLM
                                        ? link.graphCost - link.lmCost
                                            + link.gnegCost
                                        : keepLM
                                        ? link.graphCost + link.lmCost
                                        : addLM ? link.graphCost
                                        : link.graphCost - link.lmCost)
                                let baseFirst = hyp.firstCost
                                    + link.acousticCost + link.graphCost
                                var next = hyp
                                next.firstCost = baseFirst
                                next.sumGraph = hyp.sumGraph + link.graphCost
                                if link.outputLabel == 0 {
                                    next.sumWordLM = hyp.sumWordLM + link.lmCost
                                }
                                next.debugAC = hyp.debugAC
                                    + amFactor * link.acousticCost
                                next.debugGram = hyp.debugGram
                                    + (storedLM
                                        ? link.graphCost - link.lmCost
                                            + link.gnegCost
                                        : keepLM
                                        ? link.graphCost + link.lmCost
                                        : addLM ? link.graphCost
                                        : link.graphCost - link.lmCost)
                                next.debugLM = hyp.debugLM
                                if link.outputLabel > 0 {
                                    guard let word = rescoreWord(
                                        link.outputLabel,
                                        map: lmModel.wordMap
                                    ) else { continue }
                                    let grammarArc: FSTArc?
                                    if let stage = stageGrammar {
                                        // lattice-lm-rescore stage config: the
                                        // grammar component is the stage's own
                                        // big-g-fst-file-list (ngasr_enum +
                                        // 1shot_datapatch), raw weights, one-sided
                                        // arcs, added to the RNN score (0x8f8284
                                        // fadd s0,s8,s10).
                                        var arc: FSTArc? = nil
                                        for lane in stage {
                                            if let a = lane.deterministicArc(
                                                state: hyp.bigG,
                                                label: link.outputLabel) {
                                                arc = a
                                                break
                                            }
                                        }
                                        grammarArc = arc
                                    } else {
                                        grammarArc = lmGraphs[0]
                                            .deterministicArc(
                                                state: hyp.bigG,
                                                label: link.outputLabel
                                            )
                                    }
                                    // Captured 0x8f8284 adds the neural LM to
                                    // the stored arc; the grammar term is kept by
                                    // default until the stored-lattice model is
                                    // exact (APPLE_ASR_RESCORE_NO_BIGG disables).
                                    let useBigG = useBigGDefault
                                    // The captured rescoring (traces/cutoff-0011ra7)
                                    // scores each arc with the neural LM only; the
                                    // stored lattice already carries the first-pass
                                    // graph, so no grammar transition is required
                                    // when NO_BIGG is set (arcs whose label has no
                                    // grammar arc still rescore).
                                    if !useBigG, grammarArc == nil {
                                        // keep the arc; bigG state unchanged
                                    } else if grammarArc == nil {
                                        continue
                                    }
                                    let bigGArc = grammarArc
                                    let context = Array(hyp.words.suffix(contextSize))
                                    let logp = try lmModel.score(
                                        context: context,
                                        word: word
                                    )
                                    guard logp.isFinite else { continue }
                                    let qnnWeight = qnnWeightDefault
                                    // OOV scoring: when NnlmDecoderWord reports
                                    // word 1 the RNN arc weight is
                                    // -score(context + [1]) + the config bias
                                    // (asset-derived, wordMap.oovBias: zh
                                    // 12.068968772888184 verified on 0011's
                                    // captured ① query for 一二线: 17.3346 =
                                    // 5.2656 + 12.0689), exactly like the
                                    // first pass's OOV path.
                                    let oovBias: Float = word == 1
                                        ? lmModel.wordMap.oovBias : 0
                                    let qnnCost = -logp + oovBias
                                    rescoreWordLinks += 1
                                    rescoreWords.insert(link.outputLabel)
                                    let rescoreDebug = rescoreDebugEnabled
                                    if rescoreDebug && rescoreDebugCount < 20000 {
                                        rescoreDebugCount += 1
                                        let dispWord = link.outputLabel
                                            < symbols.count
                                            ? symbols[link.outputLabel] : ""
                                        let symID = lmModel.wordMap.symbolID(
                                            dispWord
                                        ) ?? -1
                                        let linkTargetFrame = membership[
                                            ObjectIdentifier(link.target)
                                        ] ?? -1
                                        fputs("rarc out=\(link.outputLabel) "
                                            + "word=\(word) sym=\(symID) "
                                            + "bigG=\(bigGArc?.weight ?? 0) "
                                            + "qnn=\(qnnCost) "
                                            + "ac=\(link.acousticCost) "
                                            + "gr=\(link.graphCost) "
                                            + "lm=\(link.lmCost) "
                                            + "gn=\(link.gnegCost) "
                                            + "srcf=\(frameIndex) "
                                            + "dstf=\(linkTargetFrame) "
                                            + "disp=[\(dispWord)] ctx="
                                            + "\(context)\n", stderr)
                                    }
                                    let lmCostTerm = rescoreNegativeLM
                                        ? qnnWeight * qnnCost
                                        : qnnWeight * max(0, qnnCost)
                                    next.cost = baseCost
                                        + (useBigG ? (bigGArc?.weight ?? 0) : 0)
                                        + lmCostTerm
                                    next.w1Cost = hyp.w1Cost
                                        + rankStoredGraph(
                                            mode: rescoreRankMode,
                                            graphCost: link.graphCost,
                                            lmCost: link.lmCost,
                                            gnegCost: link.gnegCost)
                                        + rankStageTerm(
                                            mode: rescoreRankMode,
                                            weight: useBigG
                                                ? (bigGArc?.weight ?? 0) : 0)
                                        + qnnWeight * qnnCost
                                    next.sumWordLM = hyp.sumWordLM + link.lmCost
                                    next.sumGneg = hyp.sumGneg
                                        + (useBigG ? (bigGArc?.weight ?? 0) : 0)
                                    next.sumQNN = hyp.sumQNN + qnnWeight * qnnCost
                                    next.rankAc = hyp.rankAc + amFactor * link.acousticCost
                                    next.rankAc = hyp.rankAc + amFactor * link.acousticCost
                                    next.debugGram = hyp.debugGram
                                        + (keepLM ? link.graphCost + link.lmCost
                                            : addLM ? link.graphCost
                                            : link.graphCost - link.lmCost)
                                        + (useBigG ? (bigGArc?.weight ?? 0) : 0)
                                    next.debugLM = hyp.debugLM + lmCostTerm
                                    next.bigG = bigGArc?.destination ?? hyp.bigG
                                    // The determinized rescoring state must keep
                                    // enough history to distinguish paths that the
                                    // neural LM folds into the same short context
                                    // (0039: 须/需 eleven words back would merge
                                    // and the runtime's nbest-1 would be lost).
                                    // Scoring still uses suffix(contextSize).
                                    var words = hyp.words
                                    words.append(word)
                                    if words.count > 32 {
                                        words = Array(words.suffix(32))
                                    }
                                    next.words = words
                                    next.history = HistoryNode(
                                        previous: hyp.history,
                                        label: link.inputLabel,
                                        output: classMarkers
                                            .contains(link.outputLabel)
                                            ? nil : link.outputLabel
                                    )
                                    var chain = hyp.debugLinks ?? []
                                    chain.append((link.inputLabel,
                                                  link.outputLabel,
                                                  link.graphCost,
                                                  link.lmCost,
                                                  link.acousticCost,
                                                  useBigG ? (bigGArc?.weight ?? 0) : 0,
                                                  lmCostTerm,
                                                  link.gnegCost))
                                    next.debugLinks = chain
                                } else {
                                    next.cost = baseCost
                                    next.history = hyp.history
                                    next.w1Cost = hyp.w1Cost
                                        + rankStoredGraph(
                                            mode: rescoreRankMode,
                                            graphCost: link.graphCost,
                                            lmCost: link.lmCost,
                                            gnegCost: link.gnegCost)
                                    next.rankAc = hyp.rankAc + amFactor * link.acousticCost
                                    var chain = hyp.debugLinks ?? []
                                    chain.append((link.inputLabel,
                                                  link.outputLabel,
                                                  link.graphCost,
                                                  link.lmCost,
                                                  link.acousticCost,
                                                  0, 0,
                                                  link.gnegCost))
                                    next.debugLinks = chain
                                }
                                next.lastLabel = link.inputLabel
                                let key = RescoreKey(
                                    bigG: next.bigG,
                                    words: next.words
                                )
                                if let targetFrame = membership[
                                    ObjectIdentifier(link.target)
                                ] {
                                    if relax(
                                        next,
                                        into: &frameHyps[targetFrame],
                                        token: link.target,
                                        key: key,
                                        cost: next.cost
                                    ) {
                                        changed = true
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if appleASRCachedEnvironment[
                "APPLE_ASR_RESCORE_DEBUG"
            ] != nil {
                fputs("rescoreLinks=\(rescoreWordLinks) "
                    + "ctx=\(contextSize) "
                    + "distinctWords=\(rescoreWords.count)\n", stderr)
            }
            // Final arcs from the tokens of the last frame.  The rescoring
            // stage's lattice-beam bounds which first-pass paths are eligible.
            let lastIndex = frames.count - 1
            for (tokenID, bucket) in frameHyps[lastIndex].sorted(by: {
                (tokenOrder[$0.key] ?? 0) < (tokenOrder[$1.key] ?? 0)
            }) {
                guard let state = tokenState[tokenID],
                      let final = finalClosure(state) else { continue }
                for (_, hyp) in bucket.sorted(by: { $0.key < $1.key }) {
                    var eosCost: Float = 0
                    if lmFinalEnabled {
                        // The rescored-lattice final is TLG.Final (2.58) +
                        // Gneg.Final (-2.58) + QNN</s> for the stage's window:
                        // suffix(8) of [BOS]+words INCLUDING the last word.
                        // Verified on 0039's four captured ①-output finals
                        // (0.28125/0.265625/0.234375/0.234375): each equals
                        // QNNLMProbe --context <suffix-8> --word #0 exactly,
                        // because the TLG/Gneg terms cancel.
                        eosCost = try composeFinalCost(
                            graphState: hyp.bigG,
                            context: Array(hyp.words.suffix(contextSize)),
                            rescoreModel: lmModel
                        )
                    }
                    paths.append(FinalPath(
                        rescored: hyp.cost + final.1 + eosCost,
                        first: hyp.firstCost + final.1,
                        firstTotal: hyp.firstCost,
                        w1: hyp.w1Cost + final.1 + eosCost,
                        acRaw: hyp.rankAc,
                        text: renderOutputText(hyp.history),
                        tokens: renderOutputTokens(hyp.history),
                        debugLinks: hyp.debugLinks,
                        debugAC: hyp.debugAC,
                        debugGram: hyp.debugGram,
                        debugLM: hyp.debugLM,
                        debugBigG: hyp.bigG,
                        debugEOS: eosCost,
                        debugFinal1: final.1,
                        debugState: state,
                        words: hyp.words,
                        outputSymbols: historyOutputs(hyp.history),
                        sumGraph: hyp.sumGraph,
                        sumWordLM: hyp.sumWordLM,
                        sumGneg: hyp.sumGneg,
                        sumQNN: hyp.sumQNN
                    ))
                }
            }
            // Gap-6 evidence channel: dump every unique word sequence the local
            // first pass retains (all FinalPath entries deduped by words, i.e.
            // the sequences the rescore DP can enumerate), plus per-frame link
            // counts over surviving tokens (the local raw-lattice arc census) to
            // locate frames where the expansion cutoff keeps extra links versus
            // the runtime's CUTOFF_RAWLAT capture.
            if let seqDumpPath = appleASRCachedEnvironment[
                "APPLE_ASR_SEQ_DUMP"
            ], !seqDumpPath.isEmpty {
                var dump = "LINKCOUNTS"
                var totalLinks = 0
                var totalSurvivorLinks = 0
                var totalKeptTokens = 0
                for (frameIndex, frame) in frames.enumerated() {
                    let isEdge = frameIndex == 0
                        || frameIndex == frames.count - 1
                    var frameLinks = 0
                    var survivorLinks = 0
                    for token in frame.tokensByKey.values
                    where isEdge || token.survived {
                        var keptHere = 0
                        for link in token.links {
                            if linkKept(token, link) {
                                keptHere += 1
                                dump += "\nLARC f=\(frameIndex) "
                                    + "il=\(link.inputLabel) "
                                    + "ol=\(link.outputLabel) "
                                    + "gr=\(link.graphCost) "
                                    + "lm=\(link.lmCost) "
                                    + "ac=\(link.acousticCost) "
                                    + "gn=\(link.gnegCost)"
                            }
                            if link.target.survived { survivorLinks += 1 }
                        }
                        frameLinks += keptHere
                        if latticeKept(token) { totalKeptTokens += 1 }
                    }
                    totalLinks += frameLinks
                    totalSurvivorLinks += survivorLinks
                    dump += "\nLCOUNT f=\(frameIndex) links=\(frameLinks)"
                    dump += " survivorLinks=\(survivorLinks)"
                }
                dump += "\nLTOTAL links=\(totalLinks) "
                    + "survivorLinks=\(totalSurvivorLinks) "
                    + "states=\(totalKeptTokens)"
                dump += "\n"
                var seenSequences = Set<[Int]>()
                for path in paths.sorted(by: {
                    ($0.firstTotal, $0.sumGraph, $0.rescored)
                        < ($1.firstTotal, $1.sumGraph, $1.rescored)
                }) {
                    guard seenSequences.insert(path.outputSymbols).inserted
                    else { continue }
                    let rendered = path.words
                        .map(String.init).joined(separator: ",")
                    let renderedSyms = path.outputSymbols
                        .map(String.init).joined(separator: ",")
                    dump += "SEQ words=[\(rendered)] "
                        + "syms=[\(renderedSyms)] "
                        + "firstTotal=\(path.firstTotal) "
                        + "sumGraph=\(path.sumGraph) "
                        + "rescored=\(path.rescored) "
                        + "text=[\(path.text)]\n"
                }
                try? dump.data(using: .utf8)?.write(to: URL(
                    fileURLWithPath: seqDumpPath
                ))
            }
            if rescoreDebugEnabled {
                for path in paths.sorted(by: {
                    $0.rescored < $1.rescored
                }).prefix(32) {
                    fputs("rpath rescored=\(path.rescored) w1=\(path.w1) "
                        + "first=\(path.first) bigG=\(path.debugBigG) "
                        + "eos=\(path.debugEOS) "
                        + "final1=\(path.debugFinal1) state=\(path.debugState) "
                        + "text=[\(path.text)] "
                        + "ac=\(path.debugAC) gram=\(path.debugGram) "
                        + "lm=\(path.debugLM) "
                        + "sg=\(path.sumGraph) swlm=\(path.sumWordLM) "
                        + "sgn=\(path.sumGneg) sqnn=\(path.sumQNN) "
                        + "tokens=\(path.tokens)\n", stderr)
                    if let chain = path.debugLinks {
                        for (il, ol, gr, lm, ac, bg, qn, gn) in chain {
                            fputs("warc il=\(il) ol=\(ol) gr=\(gr) "
                                + "lm=\(lm) ac=\(ac) bg=\(bg) qn=\(qn) "
                                + "gn=\(gn)\n", stderr)
                        }
                    }
                }
            }
        }
        // Multi-stage pipeline (captured from the runtime's
        // OnlineLmRescoringDecoder::rescoreLatticeWithLanguageModels at
        // 0x272528 -> RescoreLatticeWithLanguageModels at 0x5EED18):
        timing["rescore_dp", default: 0] +=
            ProcessInfo.processInfo.systemUptime - rescoreStartedAt
            - (timing["ms3_realign", default: 0]
                + timing["ms3_qnn", default: 0])
        //   stage 1: compact-lattice rescore (done above -> `paths`)
        //   stage 2: fusion re-alignment (exact Viterbi, AppleRealign)
        //   stage 3: per-word ctx7 QNN rescoring of the realigned lattice
        // Final selection (traces/cutoff-0039lat.jsonl + pipe-0039.jsonl,
        // verified to 1e-4 on 4 paths): the runtime mixes the stage-1 and
        // realigned lattices path-wise,
        //   text = argmin 0.8*(stage1 w1+w2) + 0.2*(stage3 w1+w2)
        // The stage-1 term is this rescored lattice's path value (w1 plus
        // the am-scale acoustic accumulator); the stage-3 term is the
        // exact fusion realign total plus the ctx7 QNN score per word
        // (the ⑥ rescore deltas are bit-exact against the captured
        // call-3 lattice).  Candidate set (gap-2 closure, 2026-11-20):
        // the runtime beam-prunes the rescored (call-1) lattice to the
        // paths whose total (w1+w2) stays within the rescore stage's
        // lattice-beam (5.0) of the best path, and RealignAmFusionDecoder
        // ::runImpl realigns exactly that pruned lattice via
        // NbestAsFsts(nbest-size=32) (traces/gap-0039.jsonl: NbestAsFsts
        // x1=0x20; path counts 3/4/5/6/8/10/22 on 0023/0056/0010/0092/
        // 0011/0039/0164 all equal the ≤best+5 cut, never a fixed nbest).
        // Variant selection (gap-5 closure, 2026-11-21): the rescored
        // input word lattice is the DETERMINIZED first-pass lattice — one
        // alignment variant per word sequence, min first-pass (w1+w2)
        // with a w1 tie-break (see relax(); 0039 14/14 + 0011 9/9 exact,
        // incl the 全面地 510->536 variant); the word lattice also carries
        // acoustics rescaled ×(am-scale/decodable-scale) = ×1.5, which
        // equals acRaw at the default am factor.
        if let realigner, let tokenLogits, lmWeight != 0,
           !paths.isEmpty, let realignRows = realignTotalRows {
            // Per word sequence keep the runtime word lattice's variant:
            // min first-pass (w1+w2), tie-break w1 (gap-5; see relax()).
            // Multiple end-hyps can share a word sequence (different final
            // tokens / end states); the runtime's determinized word lattice
            // carries exactly one variant per sequence.
            // APPLE_ASR_PHONE_DET paths come FROM the determinized lattice,
            // which already guarantees one variant per sequence — no dedup.
            let ranked: [FinalPath]
            if phoneDetEnabled {
                ranked = paths.sorted {
                    if $0.rescored != $1.rescored {
                        return $0.rescored < $1.rescored
                    }
                    return $0.firstTotal < $1.firstTotal
                }
            } else {
                var bySequence: [[Int]: FinalPath] = [:]
                for path in paths {
                    if let existing = bySequence[path.words] {
                        if (path.firstTotal, path.sumGraph)
                            < (existing.firstTotal, existing.sumGraph) {
                            bySequence[path.words] = path
                        }
                    } else {
                        bySequence[path.words] = path
                    }
                }
                ranked = bySequence.values.sorted {
                    if $0.rescored != $1.rescored {
                        return $0.rescored < $1.rescored
                    }
                    return $0.firstTotal < $1.firstTotal
                }
            }
            let beamCutoff = (ranked.first?.rescored ?? 0) + realignBeam
            let unique = Array(
                ranked.prefix { $0.rescored <= beamCutoff }.prefix(32)
            )
            var bestCombined: Float = .infinity
            var bestResult: (String, [String])? = nil
            var ms3RealignSeconds = 0.0
            var ms3QnnSeconds = 0.0
            for path in unique {
                var wordIDs = Array(path.words.dropFirst())
                var outputSymbols = path.outputSymbols
                var text = path.text
                var tokens = path.tokens
                // Realign re-segmentation (NOTES §3.16): the runtime scans
                // each candidate's tid stream, marks mergeable seconds of
                // consecutive duplicate words and absorbs their arcs into
                // the predecessors (path totals unchanged) before the fusion
                // DP and the ⑥ rescore see the sequence.  zh never has
                // consecutive repeats, so this is the identity there.
                if let pathTids = path.tids,
                    wordIDs.count == outputSymbols.count,
                    let kept = realigner.resegmentWordIndices(
                        symbols: outputSymbols, tids: pathTids),
                    kept.count != outputSymbols.count {
                    outputSymbols = kept.map { outputSymbols[$0] }
                    wordIDs = kept.map { wordIDs[$0] }
                    text = renderOutputText(outputSymbols)
                    tokens = renderOutputTokens(outputSymbols)
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_MULTISTAGE_DEBUG"] != nil
                    {
                        fputs("ms3reseg \(outputSymbols.count)/"
                            + "\(path.outputSymbols.count) words "
                            + "text=[\(text)]\n", stderr)
                    }
                }
                let realignStartedAt = ProcessInfo.processInfo.systemUptime
                let stage3Realign = realigner.evaluateExactTotal(
                    lmWords: wordIDs,
                    outputSymbols: outputSymbols,
                    phoneLogits: tokenLogits,
                    totalRows: realignRows
                )
                ms3RealignSeconds +=
                    ProcessInfo.processInfo.systemUptime - realignStartedAt
                guard let stage3Realign else {
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_MULTISTAGE_DEBUG"] != nil {
                        fputs("ms3fail text=[\(text)] "
                            + "words=\(wordIDs) rows=\(realignRows) "
                            + "logits=\(tokenLogits.count)\n", stderr)
                    }
                    continue
                }
                let qnnStartedAt = ProcessInfo.processInfo.systemUptime
                var stage3Total = stage3Realign
                var context: [Int] = [2]
                var qnnTrace: [String] = []
                // The ⑥ DODF is the rescore interpolate mix — the SAME
                // lanes and GetBestInterpWeights EM λ as ①'s W_rescore
                // side (runtime evidence: enstress4's ⑥ per-arc lm = RNN8
                // + λ'_rnn (0.0615, EM λ_rnn ≈ 0.94) with vccom-lane dips
                // on that#1/that#3; en6's λ=(0,0,1) degenerates the mix to
                // the raw RNN8, which is why call-3 arcs read as raw
                // scores there).  zh (big-g-nnet-weight-list=1, no lanes)
                // keeps the raw RNN increment.
                let stage3Lambdas = bigGMixEnabled ? rescoreMixLambdas : nil
                let stage3Symbols = wordIDs.count == outputSymbols.count
                    ? outputSymbols : wordIDs
                var laneVccom = lmGraphs.count >= 2
                    ? lmGraphs[1].layout.startState : -1
                var laneOneShot = lmGraphs.count >= 3
                    ? lmGraphs[2].layout.startState : -1
                for (word, symbol) in zip(wordIDs, stage3Symbols)
                where word > 0 {
                    let logp = try lmModel.score(
                        context: context,
                        word: word
                    )
                    // OOV words (id 1) carry the same asset-derived bias as
                    // the first pass and the ① rescore (RecurrentNeuralDeterm
                    // inisticFst's [this+0x20] constant, wordMap.oovBias).
                    let oovBias: Float = word == 1
                        ? lmModel.wordMap.oovBias : 0
                    let rnn8 = -logp + oovBias
                    var increment = rnn8
                    if let lambdas = stage3Lambdas {
                        let vccomArc = laneVccom >= 0
                            ? lmGraphs[1].deterministicArc(
                                state: laneVccom, label: symbol) : nil
                        let oneShotArc = laneOneShot >= 0
                            ? lmGraphs[2].deterministicArc(
                                state: laneOneShot, label: symbol) : nil
                        if let mixed = Self.interpolateMixWeight(
                            lambdas: lambdas,
                            values: [vccomArc?.weight, oneShotArc?.weight, rnn8]
                        ) {
                            increment = mixed
                        }
                        // The side without an arc keeps its state.
                        laneVccom = vccomArc?.destination ?? laneVccom
                        laneOneShot = oneShotArc?.destination
                            ?? laneOneShot
                    }
                    stage3Total += increment
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_MULTISTAGE_DEBUG"] != nil {
                        qnnTrace.append(
                            "\(word):\(Array(context.suffix(8)))=\(increment)")
                    }
                    context.append(word)
                }
                // Stage-3 final: the ⑥ output lattice's final weight is the
                // stage LM's </s> term for the re-segmented window —
                // suffix(8) of [BOS]+words INCLUDING the last word (the
                // realigned lattice's own final is 0 and the TLG/Gneg terms
                // cancel; 0039's captured call-3 finals 0.28125/0.265625/
                // 0.234375 match QNNLMProbe --word #0).  en_US mixes the
                // lanes' FinalEos values with the same EM λ as the words.
                if lmFinalEnabled {
                    let eosSymbol = lmModel.wordMap.symbolID("</s>")
                    let eosWord = eosSymbol.flatMap { symbol in
                        symbol < lmModel.wordMap.symbolToWord.count
                            ? Int(lmModel.wordMap.symbolToWord[symbol])
                            : nil
                    } ?? 2
                    let logp = try lmModel.score(
                        context: context,
                        word: eosWord
                    )
                    var eosCost = -logp
                    if let lambdas = stage3Lambdas {
                        let vccomFinal = laneVccom >= 0
                            ? backoffFinal(lmGraphs[1], state: laneVccom) : nil
                        let oneFinal = laneOneShot >= 0
                            ? backoffFinal(lmGraphs[2], state: laneOneShot) : nil
                        if let mixed = Self.interpolateMixWeight(
                            lambdas: lambdas,
                            values: [vccomFinal, oneFinal, -logp]
                        ) {
                            eosCost = mixed
                        }
                    }
                    stage3Total += eosCost
                }
                if appleASRCachedEnvironment[
                    "APPLE_ASR_MULTISTAGE_DEBUG"] != nil {
                    fputs("ms3q text=[\(text)] "
                        + qnnTrace.joined(separator: " ") + "\n", stderr)
                }
                ms3QnnSeconds +=
                    ProcessInfo.processInfo.systemUptime - qnnStartedAt
                // Stage-1 w1: the runtime's ①-rescored lattice keeps the
                // stored graph (TLG, i.e. graphCost minus the first-pass LM
                // folded into word links) and swaps in the stage grammar
                // plus the rescore RNN.  The old default w1 accumulator
                // double-counted the first-pass LM (keeping graphCost whole
                // AND adding Gneg+QNN); the stored form matches the
                // captured stage-1 lattices (0023: +0.4..+3.6 vs -6.7..
                // -17.8 path-spread error, acoustics exact).  The ① final
                // (TLG final + Gneg final + QNN</s>) closes the path value:
                // 0039's captured ① winner w1 = -272.4341 = stored form +
                // final terms (the remaining -4.0033 is the two trailing
                // sil frames the local AM does not emit).
                // APPLE_ASR_PHONE_DET paths carry the same ① w1 directly
                // (word-lattice w1 + Σ s8 + s8_final, §3.3 semantics).
                let stage1W1 = path.stage1W1Direct
                    ?? (path.sumGraph - path.sumWordLM
                        + path.sumGneg + path.sumQNN
                        + path.debugFinal1 + path.debugEOS)
                let combined = 0.8 * (stage1W1 + path.acRaw)
                    + 0.2 * stage3Total
                if appleASRCachedEnvironment[
                    "APPLE_ASR_MULTISTAGE_DEBUG"] != nil {
                    fputs("ms3x combined=\(combined) "
                        + "s1=\(path.w1 + path.acRaw) "
                        + "stage1W1=\(stage1W1) "
                        + "firstTotal=\(path.firstTotal) "
                        + "w1=\(path.w1) ac=\(path.acRaw) "
                        + "s3=\(stage3Total) "
                        + "ra=\(stage3Realign) "
                        + "qnn=\(stage3Total - stage3Realign) "
                        + "text=[\(text)]"
                        + " symbols=\(outputSymbols)\n",
                        stderr)
                }
                if combined < bestCombined {
                    bestCombined = combined
                    bestResult = (text, tokens)
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_FINAL_SYMS"] != nil {
                        fputs("finalsel combined=\(combined) "
                            + "words=\(wordIDs) syms=\(outputSymbols) "
                            + "disp=\(outputSymbols.map { display(output: $0) }) "
                            + "tokens=\(tokens) text=[\(text)]\n", stderr)
                    }
                }
            }
            timing["ms3_realign", default: 0] += ms3RealignSeconds
            timing["ms3_qnn", default: 0] += ms3QnnSeconds
            if let result = bestResult {
                return result
            }
        }

        // The rescoring stage's lattice-beam bounds the lattice itself; the
        // winner is the minimum rescored-cost path among those present.
        // Optional first-pass beam eligibility (experiment): only paths
        // within N of the best first-pass cost take part in rescoring.
        // PHONE_DET paths were already cut by the determinize's own
        // element-level beam (§3.11) — no additional first-pass filter.
        let firstBeam = firstPassBeam
        func rankKey(_ p: FinalPath) -> Float {
            switch rescoreRankMode {
            case "full", "fullb", "fullrb", "baser", "gfull":
                // Full compact-lattice weight w1+w2 at effective am-scale 1
                // (captured rescoring does not rescale the acoustic).
                return p.w1 + p.acRaw
            case "":
                return p.rescored
            default:
                return p.w1
            }
        }
        if !phoneDetEnabled, firstBeam.isFinite,
           let bestFirst = paths.map(\.first).min() {
            let eligible = paths.filter { $0.first <= bestFirst + firstBeam }
            if let winner = eligible.min(by: {
                rankKey($0) < rankKey($1)
            }) {
                if rescoreDebugEnabled {
                    for path in eligible.sorted(by: {
                        rankKey($0) < rankKey($1)
                    }).prefix(8) {
                        fputs("rwin rank=\(rankKey(path)) w1=\(path.w1) "
                            + "rescored=\(path.rescored) "
                            + "first=\(path.first) text=[\(path.text)]\n",
                            stderr)
                    }
                }
                return (winner.text, winner.tokens)
            }
        }
        guard let winner = paths.sorted(by: {
            if rankKey($0) != rankKey($1) {
                return rankKey($0) < rankKey($1)
            }
            if $0.first != $1.first { return $0.first < $1.first }
            return $0.text < $1.text
        }).first else { return nil }
        if rescoreDebugEnabled {
            for path in paths.sorted(by: {
                rankKey($0) < rankKey($1)
            }).prefix(16) {
                fputs("rpath ranked=\(rankKey(path)) w1=\(path.w1) "
                    + "rescored=\(path.rescored) "
                    + "first=\(path.first) text=[\(path.text)]\n", stderr)
            }
        }
        return (winner.text, winner.tokens)
    }

    // Stored-graph term for the w1 ranking variants (see rescoreRankMode).
    private func rankStoredGraph(mode: String,
                                 graphCost: Float,
                                 lmCost: Float,
                                 gnegCost: Float = 0) -> Float {
        switch mode {
        case "w1r", "w1rb", "fullrb", "baser":
            // The rescoring stage replaces the first-pass LM; only the
            // stored graph without that LM term carries over.
            return graphCost - lmCost
        case "gfull":
            // kaldi's stored lattice keeps TLG + Gneg (the backoff acceptor)
            // and drops the neural LM term; the decode link decomposes into
            // graphCost = TLG + Gneg + RNN, so the stored weight is
            // graphCost − lmCost + gnegCost (the STORED mode expression).
            return graphCost - lmCost + gnegCost
        default:
            return graphCost
        }
    }

    private func rankStageTerm(mode: String, weight: Float) -> Float {
        switch mode {
        case "w1g", "w1r", "full":
            return 0
        default:
            return weight
        }
    }

    private var tokenState: [ObjectIdentifier: Int] = [:]

    private func finalClosure(_ state: Int) -> (Int, Float)? {
        var best: (Int, Float)?
        if let final = graph.finals[state] { best = (state, final) }
        var visited: Set<Int> = [state]
        var queue: [(Float, Int)] = [(0, state)]
        var cursor = 0
        while cursor < queue.count && cursor < maxActive {
            queue.sort { $0.0 < $1.0 }
            let (cost, current) = queue.removeFirst()
            cursor += 1
            if let value = graph.finals[current] {
                let total = cost + value
                if best == nil || total < best!.1 {
                    best = (current, total)
                }
            }
            for arc in graph.arcs(state: current) {
                let closureLabel = arc.inputLabel == 0
                guard closureLabel else { continue }
                guard !visited.contains(arc.destination) else { continue }
                visited.insert(arc.destination)
                queue.append((cost + arc.weight, arc.destination))
            }
        }
        return best
    }

    private func arcs(state: Int, label: Int) -> [FSTArc] {
        let key = UInt64(state) << 32 | UInt64(label)
        if let cached = transitions[key] { return cached }
        let result = graph.arcs(state: state, label: label)
        transitions[key] = result
        return result
    }

    private func display(label: Int) -> String {
        guard label > 0, label < displayedLabels.count else { return "" }
        let value = displayedLabels[label]
        if value.hasPrefix("###") { return "" }
        if value.contains("<pad>") { return "" }
        return value
    }

    // Text comes from the runtime word/class output symbol, not from the
    // acoustic transition label.  Class-LM markers emit no text.
    // Built per label on demand: the eager 370k-symbol map cost ~0.2s of
    // decoder init while the decode only ever touches a few thousand
    // labels.
    private var displayCacheValues: [String?] = []

    private func display(output: Int) -> String {
        guard output > 0, output < symbols.count else { return "" }
        if output >= displayCacheValues.count {
            displayCacheValues.append(
                contentsOf: repeatElement(
                    nil, count: output + 1 - displayCacheValues.count))
        }
        if let cached = displayCacheValues[output] { return cached }
        let value = displayUncached(output: output)
        displayCacheValues[output] = value
        return value
    }

    private func displayUncached(output: Int) -> String {
        guard output > 0, output < symbols.count else { return "" }
        if classMarkers.contains(output) { return "" }
        let rawSymbol = symbols[output]
        if rawSymbol.hasPrefix("\\NT-") || rawSymbol.hasPrefix("\\CS-") {
            return ""
        }
        if rawSymbol.contains("WORD-DIS") { return "" }
        var text = symbols[output]
        if text.hasPrefix("/") { text.removeFirst() }
        if text.hasSuffix("/") { text.removeLast() }
        if text.hasPrefix("▁") { text.removeFirst() }
        if text.hasSuffix("_B") || text.hasSuffix("_I")
            || text.hasSuffix("_S") || text.hasSuffix("_E") {
            text.removeLast(2)
        }
        if let slash = text.firstIndex(of: "\\") {
            text = String(text[..<slash])
        }
        // The qnnlm symmap uses ###<id> placeholders for unnamed entries
        // (e.g. class-LM internals); they are not emitted text.
        if text.hasPrefix("###") { return "" }
        return text
    }

    /// The classifier token of an output symbol: the same cleaning as
    /// `displayUncached` except that the backslash tag is KEPT (e.g.
    /// "一\number").  The runtime feeds the ITN/punc classifiers the tagged
    /// symbol string — its vocabulary row id is the tagged form (id 152 for
    /// 一\number, capture-verified in traces/punc-aishell0001.jsonl) while
    /// features and label actions use the bare word.
    private var classifierTokenCache: [String?] = []

    private func classifierToken(output: Int) -> String {
        guard output > 0, output < symbols.count else { return "" }
        if output >= classifierTokenCache.count {
            classifierTokenCache.append(
                contentsOf: repeatElement(
                    nil, count: output + 1 - classifierTokenCache.count))
        }
        if let cached = classifierTokenCache[output] { return cached }
        let value = classifierTokenUncached(output: output)
        classifierTokenCache[output] = value
        return value
    }

    private func classifierTokenUncached(output: Int) -> String {
        guard output > 0, output < symbols.count else { return "" }
        if classMarkers.contains(output) { return "" }
        let rawSymbol = symbols[output]
        if rawSymbol.hasPrefix("\\NT-") || rawSymbol.hasPrefix("\\CS-") {
            return ""
        }
        if rawSymbol.contains("WORD-DIS") { return "" }
        var text = symbols[output]
        if text.hasPrefix("/") { text.removeFirst() }
        if text.hasSuffix("/") { text.removeLast() }
        if text.hasPrefix("▁") { text.removeFirst() }
        if text.hasSuffix("_B") || text.hasSuffix("_I")
            || text.hasSuffix("_S") || text.hasSuffix("_E") {
            text.removeLast(2)
        }
        if text.hasPrefix("###") { return "" }
        return text
    }

    private func labels(from tail: LabelNode?) -> [Int] {
        var reversed: [Int] = []
        reversed.reserveCapacity(tail?.count ?? 0)
        var node = tail
        while let current = node {
            reversed.append(current.label)
            node = current.previous
        }
        return reversed.reversed()
    }

    private func historyLabels(_ tail: HistoryNode?) -> [Int] {
        var reversed: [Int] = []
        reversed.reserveCapacity(tail?.count ?? 0)
        var node = tail
        while let current = node {
            reversed.append(current.label)
            node = current.previous
        }
        return reversed.reversed()
    }

    private func historyOutputs(_ tail: HistoryNode?) -> [Int] {
        var reversed: [Int] = []
        var node = tail
        while let current = node {
            if let output = current.output, output != 0 {
                reversed.append(output)
            }
            node = current.previous
        }
        return reversed.reversed()
    }

    private func historyWords(_ tail: HistoryNode?) -> [Int] {
        historyOutputs(tail)
    }

    private func historyLabels(
        after mark: HistoryNode?,
        through tail: HistoryNode?
    ) -> [Int] {
        var reversed: [Int] = []
        var node = tail
        while let current = node, current !== mark {
            reversed.append(current.label)
            node = current.previous
        }
        return reversed.reversed()
    }

    private func appendHistory(
        _ events: [ClosureEvent],
        to history: HistoryNode?
    ) -> HistoryNode? {
        var result = history
        for event in events {
            result = HistoryNode(
                previous: result,
                label: event.label,
                output: (event.output == 0
                    || classMarkers.contains(event.output))
                    ? nil : event.output
            )
        }
        return result
    }

    private func lmState(from context: [Int]) -> LMState {
        let values = Array(context.suffix(3))
        return LMState(
            history: Array(values.suffix(LMState.historyCap))
        )
    }

    private func contextWords(_ state: LMState) -> [Int] {
        var result: [Int] = []
        if state.lm3 != 0 { result.append(state.lm3) }
        if state.lm2 != 0 { result.append(state.lm2) }
        if state.lm1 != 0 { result.append(state.lm1) }
        return result
    }

    private func labels(
        after mark: LabelNode?,
        through tail: LabelNode?
    ) -> [Int] {
        var reversed: [Int] = []
        var node = tail
        while let current = node, current !== mark {
            reversed.append(current.label)
            node = current.previous
        }
        return reversed.reversed()
    }

    private func renderText(_ values: [Int]) -> String {
        var result = ""
        var previous: String?
        for label in values {
            if label == blankLabel || silenceLabels.contains(label) {
                previous = nil
                continue
            }
            guard label > 0 else { continue }
            let value = display(label: label)
            guard !value.isEmpty else { continue }
            if value == previous { continue }
            // B/I-style tokenizers can re-emit the overlapping boundary
            // character (e.g. 情况 then /况_B/); the runtime's pause
            // segmentation finalizes the first segment before that.
            if !result.isEmpty && result.hasSuffix(value) { continue }
            result += value
            previous = value
        }
        return result
    }

    private func renderText(_ tail: HistoryNode?) -> String {
        renderText(historyLabels(tail))
    }

    // Final transcript text is the sequence of word/class outputs, matching
    // the runtime's GetWords path.  Acoustic transition labels (which can be
    // ###<id> placeholders) are not text.
    /// True when the output symbol is a tagged BPE piece ("/况_B/", "X_I",
    /// ...): only those may re-emit a string-suffix of the previous word as
    /// a boundary artifact.  Plain word symbols (e.g. en_US "it") must never
    /// be dropped by the overlap rule.
    private func isBpePieceSymbol(_ output: Int) -> Bool {
        guard output > 0, output < symbols.count else { return false }
        var raw = symbols[output]
        if raw.hasPrefix("/") { raw.removeFirst() }
        if raw.hasSuffix("/") { raw.removeLast() }
        return raw.hasSuffix("_B") || raw.hasSuffix("_I")
            || raw.hasSuffix("_S") || raw.hasSuffix("_E")
    }

    private func renderOutputText(_ tail: HistoryNode?) -> String {
        renderOutputText(historyOutputs(tail))
    }

    private func renderOutputText(_ outputs: [Int]) -> String {
        var result = ""
        var previousOutput = 0
        for output in outputs {
            guard output > 0 else { continue }
            let value = display(output: output)
            guard !value.isEmpty else { continue }
            if output == previousOutput {
                // Same symbol repeated: a legitimate duplicate word
                // (aishell_0105 中晶晶, aishell_0083 票价价外, 34 chars
                // across the oracle suite).  Keep it.
                result += value
            } else if isBpePieceSymbol(output),
                      !result.isEmpty && result.hasSuffix(value) {
                // Different symbol with overlapping display text: a
                // B/I-tokenizer boundary artifact (e.g. 情况 then /况_B/
                // re-emits 况).  The runtime's pause segmentation finalizes
                // the first segment before that, so skip.  Restricted to
                // tagged BPE pieces: otherwise a legitimate short word that
                // happens to be a string-suffix of the previous word is
                // dropped (en_US "admit" + "it" -> "admit").
                previousOutput = output
                continue
            } else {
                result += value
            }
            previousOutput = output
        }
        return result
    }

    /// Token sequence of the winning path: the same values renderOutputText
    /// joins, kept as separate tokens for the ITN stage.
    private func renderOutputTokens(_ tail: HistoryNode?) -> [String] {
        renderOutputTokens(historyOutputs(tail))
    }

    private func renderOutputTokens(_ outputs: [Int]) -> [String] {
        var result: [String] = []
        var previousOutput = 0
        var joined = ""
        for output in outputs {
            guard output > 0 else { continue }
            let value = classifierToken(output: output)
            guard !value.isEmpty else { continue }
            if output == previousOutput {
                // Same symbol repeated: legitimate duplicate word
                // (aishell_0105 中晶晶).  Keep both tokens.
                joined += value
                result.append(value)
            } else if isBpePieceSymbol(output),
                      !joined.isEmpty && joined.hasSuffix(value) {
                // Different symbol with overlapping display text: a B/I
                // tokenizer boundary artifact.  Skip.  Tagged pieces only
                // (see renderOutputText: "admit" + "it" must be kept).
                previousOutput = output
                continue
            } else {
                joined += value
                result.append(value)
            }
            previousOutput = output
        }
        return result
    }

    private func wordID(output: Int) -> Int? {
        if let direct = wordIDsByOutput[output] { return direct }
        guard output > 0, output < symbols.count else { return nil }
        return lm?.wordMap.wordID(
            displaySymbol: symbols[output], symbolIndex: output)
    }

    private func scoreCompletedSegment(
        history: HistoryNode?,
        from mark: HistoryNode?,
        context: inout [Int]
    ) throws -> Float {
        guard let lm, lmWeight != 0, mark !== history else { return 0 }
        let segment = historyLabels(after: mark, through: history)
        let text = renderText(segment)
        guard !text.isEmpty else { return 0 }
        var cost: Float = 0
        for word in lm.wordMap.segment(text) {
            cost -= lmWeight * (try lm.score(
                context: context,
                word: word
            ))
            context.append(word)
        }
        return cost
    }

    private func scoreCompletedText(
        _ text: String,
        context: inout [Int]
    ) throws -> Float {
        guard let lm, lmWeight != 0, !text.isEmpty else { return 0 }
        var cost: Float = 0
        for word in lm.wordMap.segment(text) {
            cost -= lmWeight * (try lm.score(
                context: context,
                word: word
            ))
            context.append(word)
        }
        return cost
    }

    // Follow the backoff (epsilon) chain of a deterministic on-demand FST to
    // its final weight.  Returns nil when no final is reachable.
    private func backoffFinal(
        _ fst: QuantizedFST,
        state: Int,
        depth: Int = 0
    ) -> Float? {
        if let value = fst.finals[state] { return value }
        guard depth < 8 else { return nil }
        guard let arc = fst.arcs(state: state)
            .first(where: { $0.inputLabel == 0 })
        else { return nil }
        guard let tail = backoffFinal(
            fst,
            state: arc.destination,
            depth: depth + 1
        ) else { return nil }
        return arc.weight + tail
    }

    // Final cost of the composed on-demand LM: Backoff(Gneg).Final(state) plus
    // the RNN's end-of-sentence unit score for the history.  The runtime adds
    // these per LM state when a hypothesis is finalized (PruneForwardLinksFinal
    // at 0x3f1430 for the RNN part).  The grammar asset (Gneg) has a single
    // final state (0, weight -2.58): Compose.Final is +inf in every other
    // state, so a hypothesis whose grammar state is not final cannot end.
    private func composeFinalCost(
        graphState: Int,
        context: [Int],
        rescoreModel: AppleQNNLM? = nil
    ) throws -> Float {
        // `rescoreModel` scores the lattice-rescoring stage's final with the
        // stage's own QNN instance and window (8); the default path uses the
        // first-pass instance (window 4).
        let model = rescoreModel ?? lm
        guard let model, lmWeight != 0 else { return 0 }
        var cost: Float = 0
        if let gneg = lmGraphs.first {
            // The grammar asset is a backoff acceptor: an epsilon arc is the
            // backoff transition (Gneg: state 6 --eps--> final state 0,
            // weight -2.58).  BackoffDeterministicOnDemandFst::Final follows
            // those epsilon arcs, so a state without its own final weight
            // inherits the destination's final through the epsilon arc.
            if bigGMixEnabled, lmGraphs.count >= 3,
               graphState >= 0, graphState < laneTripleStates.count {
                // en_US mix (bit-exact GetInterpolatedWeight replay, same
                // as the arc path; interp dumps in traces/interp-en1b):
                //   final = gnegFinal + -(max(v) + logf(sum(exp(v-max))))
                // with v_i = -(lambda_i + final_i) over (vccom, 1shot,
                // RNN</s>) in pair order and lambda = -logf(Float(w)).
                let triple = laneTripleStates[graphState]
                var gnegFinal: Float = 0
                var mainPresent = false
                if let value = backoffFinal(gneg, state: triple.0) {
                    gnegFinal = value
                    mainPresent = true
                }
                var pushed: [Float] = []
                for (index, lane) in lmGraphs[1...].enumerated() {
                    let laneState = index == 0 ? triple.1 : triple.2
                    if let value = backoffFinal(lane, state: laneState) {
                        let laneWeight = index + 1 < lmGraphWeights.count
                            ? lmGraphWeights[index + 1] : 0
                        if laneWeight > 0 {
                            let laneLambda = Float(-log(Double(laneWeight)))
                            pushed.append(-(laneLambda + value))
                        }
                    }
                }
                let eosSymbol = model.wordMap.symbolID("</s>")
                let eos = eosSymbol.flatMap { symbol in
                    symbol < model.wordMap.symbolToWord.count
                        ? Int(model.wordMap.symbolToWord[symbol])
                        : nil
                } ?? 2
                let logp = try model.score(context: context, word: eos)
                if logp.isFinite, mainPresent, lmWeight > 0 {
                    let mainLambda = Float(-log(Double(lmWeight)))
                    pushed.append(-(mainLambda + -logp))
                }
                if pushed.isEmpty { return .infinity }
                var maxValue = pushed[0]
                for value in pushed[1...] where value > maxValue {
                    maxValue = value
                }
                var sum: Float = 0
                for value in pushed {
                    let diff = value - maxValue
                    if diff >= -15.942_384_719_848_632_8 {
                        sum += exp(diff)
                    }
                }
                guard sum > 0 else { return .infinity }
                return gnegFinal + (-(maxValue + log(sum)))
            }
            guard let value = backoffFinal(gneg, state: graphState)
            else { return .infinity }
            cost += value
        }
        let eosSymbol = model.wordMap.symbolID("</s>")
        let eos = eosSymbol.flatMap { symbol in
            symbol < model.wordMap.symbolToWord.count
                ? Int(model.wordMap.symbolToWord[symbol])
                : nil
        } ?? 2
        let logp = try model.score(context: context, word: eos)
        if logp.isFinite {
            cost -= lmWeight * logp
        }
        return cost
    }

    func setWordBoundaryKinds(_ kinds: [Int: String]) {
        boundaryKinds = kinds
    }

    private func isBoundary(_ output: Int) -> Bool {
        output > 0 && output < boundaryOutputs.count
            && boundaryOutputs[output]
    }

    private func advanceLMState(
        hypothesis: SearchHypothesis,
        output: Int,
        applyRNN: Bool = true,
        allowOracle: Bool = true
    ) throws -> LMAdvance? {
        // APPLE_ASR_COMPOSE_SEQ=1: one line per compose query (label != 0)
        // in execution order, mirroring the runtime's ComposeDeterministic
        // OnDemandFst::GetArc funnel (traces/clcompose-*.jsonl) so the two
        // query streams can be diffed positionally to locate the first
        // divergence in compose-state id allocation.
        if composeSeqTrace, output != 0 {
            let result = try advanceLMStateImpl(
                hypothesis: hypothesis, output: output,
                applyRNN: applyRNN, allowOracle: allowOracle
            )
            let srcId = composeStateIds[
                hypothesis.lmGraphState] ?? -1
            if let result {
                let dstId = composeStateIds[
                    result.graphState] ?? -1
                fputs("CQ f=\(currentFrame) out=\(output) "
                    + "src=\(hypothesis.lmGraphState.first)/"
                    + "\(hypothesis.lmGraphState.second)#\(srcId) ok=1 "
                    + "dst=\(result.graphState.first)/"
                    + "\(result.graphState.second)#\(dstId) "
                    + "w=\(String(format: "%.6f", result.cost))\n",
                    stderr)
            } else {
                fputs("CQ f=\(currentFrame) out=\(output) "
                    + "src=\(hypothesis.lmGraphState.first)/"
                    + "\(hypothesis.lmGraphState.second)#\(srcId) ok=0\n",
                    stderr)
            }
            return result
        }
        return try advanceLMStateImpl(
            hypothesis: hypothesis, output: output,
            applyRNN: applyRNN, allowOracle: allowOracle
        )
    }

    private func advanceLMStateImpl(
        hypothesis: SearchHypothesis,
        output: Int,
        applyRNN: Bool = true,
        allowOracle: Bool = true
    ) throws -> LMAdvance? {
        if output == 0 {
            return LMAdvance(
                graphState: hypothesis.lmGraphState,
                lmState: hypothesis.lmState,
                cost: 0
            )
        }
        if allowOracle, let oracle = lmOracle {
            let key = (Int64(hypothesis.lmGraphState.first) << 32)
                | Int64(UInt32(truncatingIfNeeded: output))
            traceQuery(hypothesis.lmGraphState.first, output)
            if let arc = oracle[key] {
                oracleHitKeys.insert(key)
                if oracleCompare, oracleCompareLogged < 200,
                   let own = try advanceLMState(
                        hypothesis: hypothesis, output: output,
                        applyRNN: applyRNN, allowOracle: false) {
                    let diff = arc.0 - own.cost
                    oracleCompareMaxDiff = max(oracleCompareMaxDiff, abs(diff))
                    if abs(diff) > 1e-4 {
                        oracleCompareLogged += 1
                        fputs("oracle diff lm=\(hypothesis.lmGraphState.first) "
                            + "label=\(output) captured=\(arc.0) "
                            + "ours=\(own.cost) next=\(arc.1) "
                            + "oursNext=\(own.graphState.first)\n",
                            stderr)
                    }
                }
                return LMAdvance(
                    graphState: LMGraphState(
                        first: arc.1,
                        second: hypothesis.lmGraphState.second
                    ),
                    lmState: hypothesis.lmState,
                    cost: arc.0
                )
            }
            oracleMisses += 1
            oracleMissKeys.insert(key)
            if oracleDebug && oracleMissLogs < 40 {
                oracleMissLogs += 1
                fputs(
                    "oracle miss lm=\(hypothesis.lmGraphState.first) "
                        + "label=\(output) graph=\(hypothesis.state)\n",
                    stderr
                )
            }
            if oracleFallback {
                return LMAdvance(
                    graphState: hypothesis.lmGraphState,
                    lmState: hypothesis.lmState,
                    cost: 0
                )
            }
            // APPLE_ASR_ORACLE_FALLBACK=lm: queries the capture did not
            // cover are scored by our own LM instead of being pruned.
            if !oracleFallbackLM { return nil }
        }
        // Component 1: BackoffDeterministicOnDemandFst over the bigG lane
        // pair.  The runtime's composed weight decomposes exactly into the
        // component GetArc weights (traces/rnntrace-0010.jsonl: class 16933 =
        // Gneg -9.043038 + RNN 15.3828125 = 6.339774), but the ngram-side
        // lane for plain words could not yet be reproduced from the asset
        // FSTs (ngasr_enum reads 11.695651 where the runtime composes
        // 12.484375), so the empirically calibrated Gneg pair stays until
        // that lane is captured precisely.
        traceQuery(hypothesis.lmGraphState.first, output)
        let inSymbolTable = output < symbols.count
        let isPieceSymbol = inSymbolTable && isPieceByOutput[output]
        let isClassSymbol = inSymbolTable && isClassByOutput[output]
        var cost: Float = 0
        var bigGState = hypothesis.lmGraphState.first
        if !rnnOnlyLM {
            if let cached = bigGCacheArc(
                hypothesis.lmGraphState.first, output
            ) {
                cost = cached.cost
                bigGState = cached.state
                mixMainPresent = cached.mixMain != nil
                mixLaneCosts = cached.mixLanes
                if bigGState < 0 { return nil }
            } else if bigGMixEnabled {
                guard bigGState >= 0, bigGState < laneTripleStates.count
                else { return nil }
                let triple = laneTripleStates[bigGState]
                let mainArc = lmGraphs[0].deterministicArc(
                    state: triple.0, label: output)
                let lane1Arc = lmGraphs[1].deterministicArc(
                    state: triple.1, label: output)
                let lane2Arc = lmGraphs[2].deterministicArc(
                    state: triple.2, label: output)
                guard mainArc != nil || lane1Arc != nil || lane2Arc != nil
                else {
                    nilBigG += 1
                    return nil
                }
                cost = mainArc?.weight ?? 0
                mixMainPresent = mainArc != nil
                mixLaneCosts = [lane1Arc?.weight, lane2Arc?.weight]
                let next0 = mainArc?.destination ?? triple.0
                let next1 = lane1Arc?.destination ?? triple.1
                let next2 = lane2Arc?.destination ?? triple.2
                let key = (Int64(next0) << 40) | (Int64(next1) << 20)
                    | Int64(next2)
                if let existing = laneTripleToState[key] {
                    bigGState = existing
                } else {
                    bigGState = laneTripleStates.count
                    laneTripleStates.append((next0, next1, next2))
                    laneTripleToState[key] = bigGState
                }
            } else if lmLaneLimit >= 2, lmGraphs.count >= 2 {
                guard bigGState >= 0, bigGState < lanePairStates.count
                else { return nil }
                let pair = lanePairStates[bigGState]
                // InterpolateDeterministicOnDemandFst: a label only needs to
                // exist in one component; the missing side keeps its state and
                // contributes nothing.
                let a0 = lmGraphs[0].deterministicArc(
                    state: pair.0, label: output)
                let a1 = lmGraphs[1].deterministicArc(
                    state: pair.1, label: output)
                guard a0 != nil || a1 != nil else {
                    nilBigG += 1
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_LM_NIL_DEBUG"] != nil {
                        fputs("lmnil out=\(output) pair=\(pair.0)/\(pair.1) "
                            + "piece=\(isPieceSymbol) class=\(isClassSymbol) "
                            + "disp=[\(output < symbols.count ? symbols[output] : "")]\n",
                            stderr)
                    }
                    if nonemitDebug && nextDebugTokenID <= 64 {
                        fputs("lm nil bigG output=\(output) "
                            + "state=\(hypothesis.lmGraphState.first)\n",
                            stderr)
                    }
                    return nil
                }
                cost = (a0.map { lmGraphWeights[0] * $0.weight } ?? 0)
                    + (a1.map { lmGraphWeights[1] * $0.weight } ?? 0)
                let next0 = a0?.destination ?? pair.0
                let next1 = a1?.destination ?? pair.1
                let key = (Int64(next0) << 32)
                    | Int64(UInt32(truncatingIfNeeded: next1))
                if !noLaneMerge, let existing = lanePairToState[key] {
                    bigGState = existing
                } else {
                    bigGState = lanePairStates.count
                    lanePairStates.append((next0, next1))
                    lanePairToState[key] = bigGState
                }
            } else {
                guard let bigG = lmGraphs[0].deterministicArc(
                    state: hypothesis.lmGraphState.first,
                    label: output
                ) else {
                    nilBigG += 1
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_LM_NIL_DEBUG"] != nil {
                        fputs("lmnil out=\(output) "
                            + "state=\(hypothesis.lmGraphState.first) "
                            + "piece=\(isPieceSymbol) class=\(isClassSymbol) "
                            + "disp=[\(output < symbols.count ? symbols[output] : "")]\n",
                            stderr)
                    }
                    if nonemitDebug && nextDebugTokenID <= 64 {
                        fputs("lm nil bigG output=\(output) "
                            + "state=\(hypothesis.lmGraphState.first)\n",
                            stderr)
                    }
                    return nil
                }
                cost = bigG.weight
                if nonemitDebug && nextDebugTokenID <= 64 {
                    fputs("bigG weight out=\(output) w=\(bigG.weight) "
                        + "start=\(hypothesis.lmGraphState.first)\n", stderr)
                }
                bigGState = bigG.destination
            }
        }
        if !rnnOnlyLM {
            bigGStore(
                hypothesis.lmGraphState.first, output, cost, bigGState,
                mixMain: bigGMixEnabled && mixMainPresent ? cost : nil,
                mixLanes: bigGMixEnabled ? mixLaneCosts : []
            )
        }
        let bigGCost = cost
        var rnnState = hypothesis.lmGraphState.second
        var lmState = hypothesis.lmState
        // The RNN arc's own cost (the en_US mix component value); only the
        // non-mix path multiplies it by lmWeight when folding into cost.
        var rnnMixCost: Float = 0
        // Piece arcs (/X_B/, /X_I/): the runtime keeps them alive with the
        // Gneg piece-gate weight alone (captured Backoff GetArc 835 ->
        // weight 0, nextstate 5; RecurrentNeuralDeterministicFst::GetArc
        // returns ok=0 for every piece label, 113/113 in traces/
        // cutoff-0092q), which is what makes lexicon-external characters
        // (standalone 一 has no lexicon.map entry) and digit compounds
        // (aishell_0092 二零一二年) reachable.  Our RNN currently gives the
        // OOV continuation a stronger penalty than the runtime's, so with
        // the shared OOV path enabled the near-tie set regresses (gate24:
        // 173 vs 177) while digits still decode as their blank competitors;
        // the exact runtime piece cost (between 0 and the +12.0689 OOV bias
        // form) is the next capture target.  zh keeps the rejection default
        // (177/200 calibration); APPLE_ASR_PIECE_LM=1 routes pieces through
        // the shared OOV path below (symbolToWord maps them to sentinel 1).
        // en_US piece labels instead stay in the graph through the big-G
        // lanes: the RNN's label mapping rejects them (see rnnAbsentMain
        // below), so their compose arc is Backoff(Gneg)'s zero-weight
        // piece gate plus the lane-only mix.
        let pieceLMActive = pieceLMOverride != nil
            ? pieceLMOverride != "0"
            : bigGMixEnabled
        if isPieceSymbol, !pieceLMActive {
            nilMapped += 1
            return nil
        }
        // Component 2: LeftContext<RecurrentNeural> (QNNLM).
        let isNonterminal = isClassSymbol
        // en_US: the interpolation's main component is the compose
        // Compose(Backoff(Gneg), LeftContext(RNN)) — when either side has
        // no arc the whole main component is absent from the mix and BOTH
        // its sides keep their state; the arc survives through the big-G
        // lanes alone.  Two absent cases (bit-verified on en6): Backoff
        // (Gneg) without an arc for the label (mixMainPresent false), and
        // piece labels — the RNN's NnlmDecoderWord label mapping rejects
        // them (the en-rnn traces never query the inner RNN for a slashed
        // symbol), e.g. compose (1, 647) = -ln(0.05*e^-19.9773445) =
        // 22.973076 with Backoff(Gneg)'s zero-weight piece-gate arc as the
        // A side.  zh keeps the plain two-component compose semantics.
        let rnnAbsentMain = bigGMixEnabled
            && (!mixMainPresent || isPieceSymbol)
        if applyRNN, let lm, lmWeight != 0, output > 0, !rnnAbsentMain,
           (!rnnNonterminalOnly || isNonterminal) {
            // supported-lme-template-list labels: the runtime's RNN FST
            // returns no arc for them (LME component owns those classes).
            if rnnRejectLabels.contains(output) {
                nilReject += 1
                return nil
            }
            // The runtime maps the arc olabel with
            // NnlmDecoderWord::GetWordId.  Captured QNN requests show the
            // first-pass LM's vectors in the wordmap word-id space
            // (e.g. [2,94755,248,6773] for 土地), and the graph's word
            // symbols map through the wordmap (symbol 146682 -> 6773).
            // Pure word-id labels occur in the rescoring LM's namespace;
            // the text round-trip below reproduces the same word for the
            // word symbols the first-pass graph actually expands.
            let display = output < symbols.count ? symbols[output] : ""
            // Captured RecurrentNeuralDeterministicFst::GetArc results
            // (traces/cutoff-0000rnn.jsonl): every slashed lexicon symbol
            // (/X_B/, /X_I/) is rejected for all LM states (44/44), while
            // plain word symbols (268235 甚, 333302 身身) and non-LME templates
            // are accepted.
            // The runtime's composed first-pass LM is an
            // InterpolateDeterministicOnDemandFst: a label only needs an arc
            // in one component, the missing side keeps its state and
            // contributes nothing.  Piece symbols (/X_B/, /X_I/) have arcs in
            // the Gneg piece gate (captured Backoff GetArc 835 -> weight 0,
            // nextstate 5) but none in the RNN's label space; the RNN wrapper
            // still scores them through the OOV path (captured qnnio unit=1
            // queries in traces/cutoff-0007nnlm4.jsonl, word 1 with the
            // 12.068968772888184 = ln(174376) bias, e.g. score -5.04296875 ->
            // cost 17.11; the captured rn_context [2,49,77,1] shows word 1
            // entering the context).  Dropping these arcs outright instead
            // made every lexicon-external character unreachable (standalone
            // 一 has no lexicon.map entry) and lost digit compounds
            // (aishell_0092 二零一二年 decoded as 二零二年).  The flow below
            // already implements the OOV path for wordmap labels whose
            // symbolToWord entry is the sentinel 1; piece labels take the
            // same path because symbolToWord maps them to 1 as well.
            // Template classes (\NT-*/\CS-*): captured rnnget data shows the
            // RNN accepts every class label except the five LME templates
            // (rejected above via rnnRejectLabels).  \CS-*-start/end carry
            // the wordmap sentinel yet are accepted (16956 ok=1, weights
            // 18.9/17.96/17.68 by state); their class-dependent scoring uses
            // the base class's word (\CS-GeoBizName -> 3), which is also what
            // the runtime appends to the RNN context (captured rn_context
            // [2,3]).
            // Memoized per-label form of
            // lm.wordMap.wordID(displaySymbol: symbols[output]) — the string
            // normalization + two dictionary probes it replaces ran on every
            // compose query.
            let viaSymbol: Int?
            if inSymbolTable {
                let memo = viaSymbolByOutput[output]
                if memo == -1 {
                    let word = lm.wordMap.wordID(
                        displaySymbol: display, symbolIndex: output)
                    viaSymbolByOutput[output] = word ?? -2
                    viaSymbol = word
                } else {
                    viaSymbol = memo == -2 ? nil : memo
                }
            } else {
                viaSymbol = lm.wordMap.wordID(displaySymbol: display)
            }
            // Captured compose queries (traces/cutoff-0000lmq4.jsonl): the
            // runtime's NnlmDecoderWord maps the raw olabel through the
            // wordmap's symbol table (symbolToWord), not through the display
            // symbol; labels whose entry is the sentinel 1 fail with ok=0.
            // APPLE_ASR_SYMBOLMAP_ONLY tests that mapping exclusively.
            // Captured compose queries (traces/cutoff-0000lmq4.jsonl) and the
            // NnlmDecoderWord dump (captured table entries 16931->26,
            // 16954->14, 122593->2884, 66901->50728) show the runtime maps the
            // raw olabel through that flat label->word table.  The display
            // symbol can disagree (122916 displays "北景街" but the table says
            // 1 = OOV), and the runtime's OOV path then appends word 1.
            // APPLE_ASR_WORDMAP_FALLBACK restores the display-symbol mapping.
            let entry = output < lm.wordMap.symbolToWord.count
                ? Int(lm.wordMap.symbolToWord[output]) : 0
            let mapped = symbolMapOnly ? entry : (viaSymbol ?? entry)
            if let wanted = lmOutputWanted, output == wanted,
               lmOutputLogged < 20 {
                lmOutputLogged += 1
                fputs("lmout out=\(output) disp=[\(display)] "
                    + "via=\(viaSymbol.map(String.init) ?? "nil") "
                    + "symToWord=\(output < lm.wordMap.symbolToWord.count ? Int(lm.wordMap.symbolToWord[output]) : -9) "
                    + "mapped=\(mapped)\n", stderr)
            }
            // word id 1 is the wordmap's generic sentinel (symbolToWord
            // maps every unmapped subword tag to 1).  The runtime's RNN
            // returns no arc for such labels, so the composed LM must drop
            // the arc instead of scoring it cheaply.
            let unkFallback = rnnUnkFallback
            // Captured compose LM queries (traces/cutoff-0000lmq4.jsonl):
            // labels whose symbol is missing from the RNN wordmap (e.g. 5927
            // 闰_I) come back ok=0 and the arc is dropped; only mapped words
            // and nonterminal templates succeed.  APPLE_ASR_STRICT_WORDMAP
            // enforces that rejection instead of the legacy fallback.
            let strictWordmap = self.strictWordmap
            if strictWordmap, viaSymbol == nil, output < 100_000 {
                nilMapped += 1
                return nil
            }
            // Captured RecurrentNeuralDeterministicFst::GetArc accepts
            // symbols whose wordmap entry is the unknown-word sentinel
            // (372550 齫 -> symbolToWord 1, ok=1 in the 0007 trace), so only a
            // zero entry (no word at all) is rejected here.
            guard mapped >= 1 else {
                nilMapped += 1
                if unkFallback {
                    let pair = LMGraphState(
                        first: bigGState,
                        second: hypothesis.lmGraphState.second
                    )
                    return LMAdvance(
                        graphState: pair,
                        lmState: hypothesis.lmState,
                        cost: cost
                    )
                }
                if nilMapDebugEnabled, nilMapLogged < 25 {
                    nilMapLogged += 1
                    let disp = display
                    let raw = output < lm.wordMap.symbolToWord.count
                        ? Int(lm.wordMap.symbolToWord[output]) : -9
                    var viaID = lm.wordMap.wordID(displaySymbol: disp)
                    var altText = ""
                    if viaID == nil {
                        var stripped = disp
                        for prefix in ["\\CS-", "\\NT-"] {
                            if stripped.hasPrefix(prefix) {
                                stripped.removeFirst(prefix.count)
                            }
                        }
                        for suffix in ["-start", "-end"] {
                            if stripped.hasSuffix(suffix) {
                                stripped.removeLast(suffix.count)
                            }
                        }
                        if stripped != disp,
                           let alt = lm.wordMap.wordID(displaySymbol: stripped) {
                            viaID = alt
                            altText = " stripped=[\(stripped)]"
                        }
                    }
                    let idText = viaID.map { String($0) } ?? "nil"
                    fputs("nilmap out=\(output) disp=[\(disp)] "
                        + "symToWord=\(raw) wordID=\(idText)\(altText)\n",
                        stderr)
                }
                return nil
            }
            // Symbols without a wordmap word entry are scored by their own
            // symbol id: the captured closure arc 372550/346357 (齫/鉳,
            // symbolToWord 1) has distinct LM costs in the runtime, which the
            // QNN reproduces with unit == the symbol id (probe: ctx [2] ->
            // -4.747 vs -6.141 for unit 1).
            // OOV scoring, from the RecurrentNeuralDeterministicFst
            // disassembly (0x188a18-0x188bf0): when NnlmDecoderWord reports
            // the OOV word (GetWordId == 1, captured [this+0x1c]=1 for these
            // labels) the arc weight is
            //     -score(context + [1]) + [this+0x20]
            // where [this+0x20] is a constant bias read from the model config
            // (asset-derived, wordMap.oovBias: lldb reads via tools/
            // RnnBiasProbe.py give zh 12.068968772888184 = ln(174376) and
            // en_US 13.372969627380371 = ln(642402) — both = ln(#symbolToWord
            // entries mapping to the word-1 sentinel)).
            // Verified on 372550 (ctx [2]: 6.1484375+12.068969 = 18.217407)
            // and 16950 (ctx [2,2884]: 5.0429688+12.068969 = 17.111938) and
            // on \CS-GeoBizName-start 16956 (18.93225 = 6.86328125+12.0689).
            let word = mapped > 1 ? mapped : 1
            let oovBias: Float = mapped > 1
                ? 0 : lm.wordMap.oovBias
            guard rnnState >= 0, rnnState < rnnStateToContext.count else {
                nilRnnState += 1
                if nonemitDebug && nextDebugTokenID <= 64 {
                    fputs("lm nil rnnstate output=\(output)\n", stderr)
                }
                return nil
            }
            let context = rnnStateToContext[rnnState]
            if ctxTraceEnabled, currentFrame <= 20 {
                fputs("ctx \(currentFrame) \(word) "
                    + "\(contextWords(context))\n", stderr)
            }
            let key = (Int64(rnnState) << 32) | Int64(UInt32(bitPattern: Int32(output)))
            let arc: RNNArc
            if let cached = rnnArcCache[key] {
                arc = cached
            } else {
                // The runtime scores with the RNN state's FULL context
                // vector (suffix(4) of [BOS]+words; aishell_0039 evidence:
                // 更 at state ctx [7665,6942,5687,6891] scores 5.5234375 —
                // suffix(3) gives 5.6328125 and misses).  The state history
                // is already capped at the 4-entry window, so pass it whole.
                let logProbability = try lm.score(
                    context: context.history,
                    word: word
                )
                let nextContext = context.appending(word)
                let nextState: Int
                var createdState = false
                if let existing = rnnContextToState[nextContext] {
                    nextState = existing
                } else {
                    nextState = rnnStateToContext.count
                    rnnStateToContext.append(nextContext)
                    rnnContextToState[nextContext] = nextState
                    createdState = true
                }
                if rnnQueryTrace {
                    fputs("RNN f=\(currentFrame) s=\(rnnState) "
                        + "l=\(output) word=\(word) next=\(nextState) "
                        + "new=\(createdState ? 1 : 0) "
                        + "w=\(-logProbability + oovBias) "
                        + "ctx=\(contextWords(context))\n", stderr)
                }
                arc = RNNArc(
                    valid: logProbability.isFinite,
                    // The runtime returns the raw negated log-probability
                    // (captured arcs carry small negative values too, e.g.
                    // 16931 at -0.0011); the OOV path adds [this+0x20].
                    cost: -logProbability + oovBias,
                    nextState: nextState,
                    nextContext: nextContext
                )
                rnnArcCache[key] = arc
            }
            guard arc.valid else {
                if nonemitDebug && nextDebugTokenID <= 64 {
                    fputs("lm nil rnn output=\(output) word=\(word)\n",
                          stderr)
                }
                return nil
            }
            rnnState = arc.nextState
            lmState = arc.nextContext
            // en_US mix: the RNN IS the interpolation's main lane at
            // lmWeight (big-g-nnet-weight-list 0.94); Backoff(Gneg) is the
            // compose's A side and joins linearly OUTSIDE the mixture.
            rnnMixCost = arc.cost
            cost += bigGMixEnabled ? arc.cost : lmWeight * arc.cost
        }
        if bigGMixEnabled, !rnnOnlyLM {
            // Bit-exact replay of InterpolateDeterministicOnDemandFst::
            // GetInterpolatedWeight (weightType 0, disassembly 0x18c940):
            // the ctor stores each pair weight as lambda = -logf(Float(w))
            // (bit-verified vs lldb dumps: 0x40935d8e/0x403fba14/0x3d7d7117
            // for 0.01/0.05/0.94), pushes v_i = -(lambda_i + w_i) in pair
            // order (vccom, 1shot, RNN), and returns
            //   W = -(max(v_i) + logf(sum(exp(v_i - max(v_i)))))
            // skipping terms with v_i - max < -15.9423847 (0xc17f1402).
            // Backoff(Gneg) is the compose's A side, joining linearly
            // OUTSIDE the mixture: compose cost = g + W  (bit-verified on
            // en1/en6 state-0 arcs; the interp dumps live in traces/
            // interp-en1b.jsonl / interp-en6.jsonl).
            // zh's weight-1 single lane degenerates to the linear Gneg+QNN
            // form (saturated extra = -ln(0.94) = 0.061875, exact 5 digits).
            var pushed: [Float] = []
            for (index, laneCost) in mixLaneCosts.enumerated() {
                guard let laneCost else { continue }
                let laneWeight = index + 1 < lmGraphWeights.count
                    ? lmGraphWeights[index + 1] : 0
                if laneWeight > 0 {
                    let laneLambda = Float(-log(Double(laneWeight)))
                    pushed.append(-(laneLambda + laneCost))
                }
            }
            if mixMainPresent, !rnnAbsentMain, lmWeight > 0 {
                let mainLambda = Float(-log(Double(lmWeight)))
                pushed.append(-(mainLambda + rnnMixCost))
            }
            if !pushed.isEmpty {
                var maxValue = pushed[0]
                for value in pushed[1...] where value > maxValue {
                    maxValue = value
                }
                var sum: Float = 0
                for value in pushed {
                    // Terms below the runtime's -15.9423847 floor are
                    // skipped before the expf accumulation.
                    let diff = value - maxValue
                    if diff >= -15.942_384_719_848_632_8 {
                        sum += exp(diff)
                    }
                }
                if sum > 0 {
                    cost = bigGCost + (-(maxValue + log(sum)))
                }
            }
        }
        if let lmAdvOut = appleASRCachedEnvironment[
            "APPLE_ASR_LM_ADV_OUT"
        ].flatMap({ Int($0) }), lmAdvOut == output {
            fputs("LMADV f=\(currentFrame) out=\(output) "
                + "pair=\(hypothesis.lmGraphState.first)→\(bigGState) "
                + "cost=\(cost) piece=\(isPieceSymbol) "
                + "class=\(isClassSymbol) "
                + "rnn=\(hypothesis.lmGraphState.second)→\(rnnState)\n",
                stderr)
        }
        if let handle = lmDumpHandle {
            let line = "\(currentFrame)\t\(hypothesis.lmGraphState.first)"
                + "\t\(output)\t\(bigGCost)\t\(cost)\n"
            handle.write(Data(line.utf8))
        }
        if nonemitDebug && nextDebugTokenID <= 64 {
            fputs("lm adv out=\(output) bigG=\(bigGState) "
                + "rnn=\(rnnState) ctx=\(contextWords(lmState)) "
                + "cost=\(cost)\n", stderr)
        }
        if lmDebug, lmDebugCount < 80,
           output == 268235 || output == 326538 || output == 306144 {
            lmDebugCount += 1
            let wordArcs = graph.arcs(state: hypothesis.state)
                .filter { $0.outputLabel >= 100000 }
                .prefix(6)
                .map { "\($0.outputLabel)@\(String(format: "%.2f", $0.weight))" }
                .joined(separator: ",")
            fputs("lmdbg out=\(output) bigG=\(bigGState) "
                + "rnnCtx=\(contextWords(lmState)) cost=\(cost) "
                + "graph=\(hypothesis.state) "
                + "wordArcs=[\(wordArcs)]\n", stderr)
        }
        if appleASRCachedEnvironment["APPLE_ASR_LM1_TRACE"] == "1",
           output == 1 || output == 0 {
            fputs("LM1 f=\(currentFrame) label=\(output) "
                + "bigG=\(bigGCost) cost=\(cost) "
                + "from=\(hypothesis.lmGraphState.first)\n", stderr)
        }
        // Gap 6: allocate the compose LM state id for the resulting
        // (Gneg, RNN) pair in query order — the runtime's
        // ComposeDeterministicOnDemandFst cache does exactly this, and the
        // id is the high word of the HashList key.  Bookkeeping only; the
        // ids feed nothing on the legacy (non-hash) path.
        if hashOrderEnabled {
            let resultingPair = LMGraphState(
                first: bigGState,
                second: rnnState
            )
            _ = composeStateId(for: resultingPair)
        }
        let resultingPair = LMGraphState(
            first: bigGState,
            second: rnnState
        )
        return LMAdvance(
            graphState: resultingPair,
            lmState: lmState,
            cost: cost,
            gnegCost: bigGCost
        )
    }

    // Single-event fast path of closureCandidate: the closure loop always
    // builds one ClosureEntry with exactly one event, and allocating the
    // events array per arc attempt dominated the closure cost.  Semantics
    // identical to closureCandidate(hypothesis:entry:) with
    // entry = (state: destination, cost: cost, events: [(lastLabel, output)],
    // statePath: traceEnabled ? [destination] : []).
    private func closureCandidateSingle(
        hypothesis: SearchHypothesis,
        destination: Int,
        cost: Float,
        output: Int
    ) throws -> SearchHypothesis? {
        guard let advance = try advanceLMState(
            hypothesis: hypothesis,
            output: output
        ) else {
            return nil
        }
        let label = traceEnabled ? destination : hypothesis.lastLabel
        let appendedHistory = HistoryNode(
            previous: hypothesis.history,
            label: label,
            output: (output == 0 || classMarkers.contains(output))
                ? nil : output
        )
        var pendingText = hypothesis.lmPendingText
        let boundary = isBoundary(output)
        if boundary {
            if traceEnabled && traceFullHistograms {
                lmTrace.append([
                    "stage": "closure",
                    "segment": pendingText,
                    "labels": Array(
                        historyLabels(appendedHistory).suffix(6)
                    ),
                    "output": output,
                ])
            }
            pendingText = ""
        }
        if !boundary, output > 0 {
            pendingText += display(output: output)
        }
        // Runtime ProcessNonemitting (0x3f01e0-0x3f0234): the non-emitting
        // arc's composed weight is (arc_weight + LM) added FIRST, then the
        // source cost: candidate = source + (weight + LM).  Local previously
        // did (source + weight) + LM — a different float association that
        // accrues drift on long audio (LibriSpeech 2094 name arc).
        let composedClosure = cost + advance.cost
        return SearchHypothesis(
            state: destination,
            cost: hypothesis.cost + composedClosure,
            searchCost: hypothesis.searchCost + composedClosure,
            acousticCost: hypothesis.acousticCost,
            graphCost: hypothesis.graphCost + composedClosure,
            lmCost: hypothesis.lmCost + advance.cost,
            history: appendedHistory,
            lmMark: boundary ? appendedHistory : hypothesis.lmMark,
            lmState: advance.lmState,
            lmGraphState: advance.graphState,
            lmPendingText: pendingText,
            lastLabel: label,
            // entry.statePath.dropFirst() is always empty here (the closure
            // loop builds single-event entries with a one-element statePath),
            // so the hypothesis statePath carries over unchanged.
            statePath: hypothesis.statePath
        )
    }

    private func closureCandidate(
        hypothesis: SearchHypothesis,
        entry: ClosureEntry
    ) throws -> SearchHypothesis? {
        if entry.events.count == 1, let event = entry.events.first {
            guard let advance = try advanceLMState(
                hypothesis: hypothesis,
                output: event.output
            ) else {
                return nil
            }
            let label = entry.statePath.last ?? event.label
            let appendedHistory = HistoryNode(
                previous: hypothesis.history,
                label: label,
                output: (event.output == 0
                    || classMarkers.contains(event.output))
                    ? nil : event.output
            )
            var pendingText = hypothesis.lmPendingText
            let boundary = isBoundary(event.output)
            if boundary {
                if traceEnabled && traceFullHistograms {
                    lmTrace.append([
                        "stage": "closure",
                        "segment": pendingText,
                        "labels": Array(
                            historyLabels(appendedHistory).suffix(6)
                        ),
                        "output": event.output,
                    ])
                }
                pendingText = ""
            }
            if !boundary, event.output > 0 {
                pendingText += display(output: event.output)
            }
            return SearchHypothesis(
                state: entry.state,
                cost: hypothesis.cost + entry.cost
                    + advance.cost,
                searchCost: hypothesis.searchCost + entry.cost
                    + advance.cost,
                acousticCost: hypothesis.acousticCost,
                graphCost: hypothesis.graphCost + entry.cost
                    + advance.cost,
                lmCost: hypothesis.lmCost + advance.cost,
                history: appendedHistory,
                lmMark: boundary
                    ? appendedHistory
                    : hypothesis.lmMark,
                lmState: advance.lmState,
                lmGraphState: advance.graphState,
                lmPendingText: pendingText,
                lastLabel: label,
                statePath: hypothesis.statePath
                    + (traceEnabled ? entry.statePath.dropFirst() : [])
            )
        }
        let history = appendHistory(entry.events, to: hypothesis.history)
        var lmMark = hypothesis.lmMark
        var lmGraphCost: Float = 0
        var pendingText = hypothesis.lmPendingText
        var lmState = hypothesis.lmState
        var lmGraphState = hypothesis.lmGraphState
        for event in entry.events {
            guard let advance = try advanceLMState(
                hypothesis: SearchHypothesis(
                    state: hypothesis.state,
                    cost: hypothesis.cost,
                    searchCost: hypothesis.searchCost,
                    acousticCost: hypothesis.acousticCost,
                    graphCost: hypothesis.graphCost,
                    lmCost: hypothesis.lmCost,
                    history: hypothesis.history,
                    lmMark: hypothesis.lmMark,
                    lmState: lmState,
                    lmGraphState: lmGraphState,
                    lmPendingText: hypothesis.lmPendingText,
                    lastLabel: hypothesis.lastLabel,
                    statePath: hypothesis.statePath
                ),
                output: event.output
            ) else {
                return nil
            }
            lmGraphState = advance.graphState
            lmState = advance.lmState
            lmGraphCost += advance.cost
            if isBoundary(event.output) {
                if traceEnabled && traceFullHistograms {
                    lmTrace.append([
                        "stage": "closure",
                        "segment": pendingText,
                        "labels": Array(
                            historyLabels(history).suffix(6)
                        ),
                        "output": event.output,
                    ])
                }
                lmMark = history
                pendingText = ""
            }
            pendingText += display(output: event.output)
        }
        return SearchHypothesis(
            state: entry.state,
            cost: hypothesis.cost + entry.cost + lmGraphCost,
            searchCost: hypothesis.searchCost + entry.cost + lmGraphCost,
            acousticCost: hypothesis.acousticCost,
            graphCost: hypothesis.graphCost + entry.cost + lmGraphCost,
            lmCost: hypothesis.lmCost + lmGraphCost,
            history: history,
            lmMark: lmMark,
            lmState: lmState,
            lmGraphState: lmGraphState,
            lmPendingText: pendingText,
            lastLabel: entry.events.last?.label
                ?? hypothesis.lastLabel,
            statePath: hypothesis.statePath
                + (traceEnabled ? entry.statePath.dropFirst() : [])
        )
    }

    private func makeLanguageModelPlan(
        hypothesis: SearchHypothesis,
        entry: ClosureEntry
    ) throws -> LMClosurePlan {
        var lmState = hypothesis.lmState
        var lmGraphState = hypothesis.lmGraphState
        var lmGraphCost: Float = 0
        var pendingText = hypothesis.lmPendingText
        var sawBoundary = false
        for event in entry.events {
            guard let advance = try advanceLMState(
                hypothesis: SearchHypothesis(
                    state: hypothesis.state,
                    cost: hypothesis.cost,
                    searchCost: hypothesis.searchCost,
                    acousticCost: hypothesis.acousticCost,
                    graphCost: hypothesis.graphCost,
                    lmCost: hypothesis.lmCost,
                    history: hypothesis.history,
                    lmMark: hypothesis.lmMark,
                    lmState: lmState,
                    lmGraphState: lmGraphState,
                    lmPendingText: hypothesis.lmPendingText,
                    lastLabel: hypothesis.lastLabel,
                    statePath: hypothesis.statePath
                ),
                output: event.output
            ) else {
                throw FSTError.invalid("LM graph rejected closure")
            }
            lmGraphState = advance.graphState
            lmState = advance.lmState
            lmGraphCost += advance.cost
            if isBoundary(event.output) {
                sawBoundary = true
                if traceEnabled && traceFullHistograms {
                    lmTrace.append([
                        "stage": "closure",
                        "segment": pendingText,
                        "labels": Array(
                            historyLabels(hypothesis.history).suffix(6)
                        ),
                        "output": event.output,
                    ])
                }
                pendingText = ""
            } else {
                pendingText += display(output: event.output)
            }
        }
        let lastLabel = entry.events.last?.label
            ?? hypothesis.lastLabel
        return LMClosurePlan(
            entry: entry,
            addedCost: lmGraphCost,
            lmState: lmState,
            lmGraphState: lmGraphState,
            pendingText: pendingText,
            sawBoundary: sawBoundary,
            lastLabel: lastLabel,
            key: SearchKey(
                state: entry.state,
                lmGraphState: lmGraphState
            )
        )
    }

    private func materialize(
        hypothesis: SearchHypothesis,
        expansion: SearchExpansion
    ) throws -> SearchHypothesis {
        switch expansion {
        case .epsilon(let entry):
            guard let result = try closureCandidate(
                hypothesis: hypothesis,
                entry: entry
            ) else {
                throw FSTError.invalid("LM graph rejected epsilon closure")
            }
            return result
        case .languageModel(let plan):
            let history = appendHistory(
                plan.entry.events,
                to: hypothesis.history
            )
            return SearchHypothesis(
                state: plan.entry.state,
                cost: hypothesis.cost + plan.entry.cost
                    + plan.addedCost,
                searchCost: hypothesis.searchCost + plan.entry.cost,
                acousticCost: hypothesis.acousticCost,
                graphCost: hypothesis.graphCost + plan.entry.cost,
                lmCost: hypothesis.lmCost + plan.addedCost,
                history: history,
                lmMark: plan.sawBoundary
                    ? history
                    : hypothesis.lmMark,
                lmState: plan.lmState,
                lmGraphState: plan.lmGraphState,
                lmPendingText: plan.pendingText,
                lastLabel: plan.lastLabel,
                statePath: traceEnabled
                    ? hypothesis.statePath
                        + plan.entry.statePath.dropFirst()
                    : []
            )
        }
    }

    func decode(
        acoustic: TransitionAcousticMap,
        frames: Int
    ) throws -> [TLGCandidate] {
        try decode(acoustic: acoustic, frames: frames, onFrame: nil)
    }

    /// Trailing-silence node count of a hypothesis path (§3.13): history
    /// nodes from the tail whose tid maps to a silence phone.  The
    /// first-pass model (§3.11) has phone = (tid+1)/2 and the silence
    /// family = phones.txt sil/sil_B/sil_E/sil_I/sil_S (ids 1-5); tid 0
    /// (no arc) counts as silence.  Validated 156/156 against the
    /// runtime's evalEndPoint silFrames on long3 segment 1.
    private func trailingSilenceNodes(_ tail: HistoryNode?) -> Int {
        var node = tail
        var count = 0
        while let current = node {
            let tid = current.label
            let phone = (tid + 1) / 2
            if tid != 0 && !(1...5).contains(phone) {
                return count
            }
            count += 1
            node = current.previous
        }
        return count
    }

    /// `onFrame(row, silFrames)` runs after each AM row; row is 1-based.
    /// Returning false stops decoding at that row (utterance
    /// segmentation); `segmentStoppedAt` then holds the row.
    var segmentOnFrame: ((Int, Int) -> Bool)? = nil
    var segmentStoppedAt: Int = 0

    func decode(
        acoustic: TransitionAcousticMap,
        frames: Int,
        onFrame: ((Int, Int) -> Bool)?
    ) throws -> [TLGCandidate] {
        segmentOnFrame = onFrame
        segmentStoppedAt = 0
        defer {
            segmentOnFrame = nil
        }
        let started = ProcessInfo.processInfo.systemUptime
        // Gap 6: fresh per-decode hash-order state (the runtime's decoder
        // constructs these once per recognition): the initial (Gneg, RNN)
        // compose pair gets id 0 and the bucket count starts at 1000
        // (tools/HashProbe.py live read).
        composeStateIds.removeAll(keepingCapacity: true)
        hashBucketCount = 1000
        if lmGraphs.count >= 3 {
            laneTripleStates = [(
                lmGraphs[0].layout.startState,
                lmGraphs[1].layout.startState,
                lmGraphs[2].layout.startState
            )]
            laneTripleToState.removeAll(keepingCapacity: true)
        }
        let initialFrame = DecoderFrame()
        let startHypothesis = SearchHypothesis(
            state: graph.layout.startState,
            cost: 0,
            searchCost: 0,
            acousticCost: 0,
            graphCost: 0,
            lmCost: 0,
            history: nil,
            lmMark: nil,
            lmState: LMState(history: [2]),
            lmGraphState: LMGraphState(
                // Oracle mode keys on the COMPOSE LM state (the decoder's
                // lmGraphState.first, composeStateIds start = 0).  A capture
                // converted from clcompose (compose-level GetArc) therefore
                // starts at 0; the old hardcoded 6 came from a stale
                // Backoff-level piece dump whose state space is unrelated.
                first: lmOracle != nil
                    ? (appleASRCachedEnvironment["APPLE_ASR_ORACLE_START"]
                        .flatMap { Int($0) } ?? 0)
                    : (bigGStartOverride
                        ?? ((lmLaneLimit >= 2 && lmGraphs.count >= 2)
                                || lmGraphs.count >= 3
                            ? 0 : lmGraphs[0].layout.startState)),
                second: 0
            ),
            lmPendingText: "",
            lastLabel: 0,
            statePath: traceEnabled ? [graph.layout.startState] : []
        )
        var changed = false
        var startCreated = false
        // The runtime's initial compose LM state (the Gneg start state
        // paired with the RNN's initial context) is id 0 — the start
        // token's key is therefore 0 and its bucket 0 (captured frame-0
        // head: start=(0,0)).
        composeStateIds[startHypothesis.lmGraphState] = 0
        let startToken = findOrAddToken(
            frame: initialFrame,
            key: startHypothesis.key,
            hypothesis: startHypothesis,
            changed: &changed,
            created: &startCreated
        )
        // The runtime's InitDecoding runs ProcessNonemitting over the
        // initial token (captured frame-0 token list: start + the
        // class-tag-hub token + 22 class-tag targets, costs 0/0/3.91..15.38
        // — traces/cutoff-0092.jsonl pe_entry/cutoff events, count=24).
        // The closure only processes closurePending tokens, so the start
        // token must be queued like any emission-created token.
        startToken.closurePending = true
        try processNonemitting(frame: initialFrame)
        // InitDecoding's PruneTokensForFrame: tokens above the frame-0
        // cutoff leave the list and never enter the lattice.  The decode
        // loop only marks next-frame tokens, so frame 0 is marked here
        // (the runtime's frame-0 head shows all 24 tokens below the 16.0
        // cutoff — cost_max 15.3828 in the captured cutoff event).
        if let initialCutoff = frontierCutoff(frame: initialFrame) {
            var initialToken = initialFrame.head
            while let current = initialToken {
                if current.hypothesis.cost <= initialCutoff.cutoff {
                    current.survived = true
                }
                initialToken = current.nextInFrame
            }
        }
        if appleASRCachedEnvironment["APPLE_ASR_KEYDUMP"] != nil {
            var initToken = initialFrame.head
            while let item = initToken {
                fputs("I \(item.hypothesis.state) "
                    + "\(item.hypothesis.lmGraphState.first) "
                    + "\(item.hypothesis.lmGraphState.second) "
                    + "\(item.hypothesis.cost)\n", stderr)
                initToken = item.nextInFrame
            }
        }
        if frame0Debug, !traceEnabled {
            for state in [0, 1, 2, 3, 15378, 95, 114, 118, 159, 215] {
                let list = graph.arcs(state: state)
                    .map { "(\($0.inputLabel),\($0.outputLabel),"
                        + "\($0.weight),\($0.destination))" }
                    .joined(separator: " ")
                fputs("arcs state=\(state) [\(list)]\n", stderr)
            }
        }
        if frame0Debug {
            var scanToken = initialFrame.head
            while let current = scanToken {
                let h = current.hypothesis
                fputs(
                    "f0 graph=\(h.state) lm=\(h.lmGraphState.first)"
                        + "/\(h.lmGraphState.second) cost=\(h.cost) "
                        + "ctx=\(h.lmState.lm1),\(h.lmState.lm2),\(h.lmState.lm3)\n",
                    stderr
                )
                scanToken = current.nextInFrame
            }
        }
        var activeFrames = [initialFrame]
        func frameHypotheses(_ frame: DecoderFrame) -> [SearchHypothesis] {
            var result: [SearchHypothesis] = []
            var token = frame.head
            while let current = token {
                result.append(current.hypothesis)
                token = current.nextInFrame
            }
            return result
        }
        // Tokens aligned 1:1 with `hypotheses` (same walk order): the
        // expansion attaches links to the owning token, and the previous
        // per-frame [SearchKey: DecoderToken] dictionary rebuild (one insert
        // per token + one hash lookup per expansion source) is replaced by
        // direct pair indexing.  Tokens are unique per key within a frame
        // (tokensByKey), so pairing by walk order is exact.
        func framePairs(_ frame: DecoderFrame) -> [(SearchHypothesis, DecoderToken)] {
            var result: [(SearchHypothesis, DecoderToken)] = []
            var token = frame.head
            while let current = token {
                result.append((current.hypothesis, current))
                token = current.nextInFrame
            }
            return result
        }
        var hypotheses = frameHypotheses(initialFrame)
        if reverseTokenOrder { hypotheses.reverse() }
        var sectionStarted = started
        for frame in 0..<frames {
            currentFrame = frame
            decodeFrameIndex = frame
            guard let sourceFrame = activeFrames.last else { break }
            var frameTokens = framePairs(sourceFrame)
            if reverseTokenOrder { frameTokens.reverse() }
            hypotheses = frameTokens.map(\.0)
            guard var currentCutoff = frontierCutoff(frame: sourceFrame)
            else { break }
            // Runtime SetSize policy (0x3f2154-0x3f2178): GetCutoffHelper
            // reports the FULL hash-chain length as the count (f30: 608
            // includes 72 above-cutoff tokens), and the bucket count grows to
            // (size_t)(count x [decoder+0xd0] = 2.0), grow-only.  The chain
            // (not the prune-interval-rebuilt frame list) is the count basis:
            // using the survived-only list under-counts (f30: 536 -> 1072
            // instead of 1216), which skips bucket collisions like
            // (3309,0)/(3081,0) sharing bucket 512 mod 1216 at f31 and
            // reorders the frame's hash chain away from the runtime's.
            var hashChainCount = 0
            var hashCountWalk = sourceFrame.hashHead
            while let countToken = hashCountWalk {
                hashChainCount += 1
                hashCountWalk = countToken.hashNext
            }
            if hashBucketCount < 2 * hashChainCount {
                hashBucketCount = 2 * hashChainCount
            }
            let expandDebug = appleASRCachedEnvironment[
                "APPLE_ASR_EXPAND_DEBUG"
            ] != nil
            let scoreCallsBefore = lm?.modelScoreCalls ?? 0
            nilReject = 0
            nilMapped = 0
            nilRnnState = 0
            nilBigG = 0
            var eligibleSnapshot = -1
            var currentCutoffSnapshot: Float = 0
            var expandArcs = 0
            var expandLmNil = 0
            var expandCut = 0
            var expandInserted = 0
            var expandMinDelta = Float.infinity
            var expandMaxDelta = -Float.infinity
            if let debugFrame = appleASRCachedEnvironment[
                "APPLE_ASR_SRC_DEBUG"
            ].flatMap({ Int($0) }), debugFrame == frame {
                fputs("CUT f=\(frame) cutoff=\(currentCutoff.cutoff) "
                    + "beam=\(currentCutoff.adaptiveBeam) "
                    + "limit=\(currentCutoff.limitingConstraint) "
                    + "count=\(hypotheses.count)\n", stderr)
                for h in hypotheses {
                    fputs("SRCLIST f=\(frame) state=\(h.state) "
                        + "lm=\(h.lmGraphState.first)/"
                        + "\(h.lmGraphState.second) "
                        + "cost=\(h.cost) in=\(h.cost <= currentCutoff.cutoff) "
                        + "tok=true\n", stderr)
                }
            }
            var acousticCosts: [Float] = []
            acousticCosts.reserveCapacity(16384)
            func emissionCost(_ label: Int) -> Float {
                if label < acousticCosts.count {
                    let cached = acousticCosts[label]
                    if !cached.isNaN { return cached }
                } else {
                    acousticCosts.append(
                        contentsOf: repeatElement(
                            .nan, count: label + 1 - acousticCosts.count))
                }
                let value = -acoustic.logProbability(
                    frame: frame,
                    label: label
                )
                acousticCosts[label] = value
                return value
            }
            let top: [(Float, Int)] = traceEnabled
                ? acoustic.topLabels(frame: frame, count: topK).map {
                    (-acoustic.logProbability(frame: frame, label: $0), $0)
                }
                : []
            let frameCostRow = acoustic.costRow(frame: frame)
            // Hot-path accessor: the eager per-frame row (default, no
            // oracle/debug modes) replaces the memo closure; the closure
            // remains the fallback for the gated modes.
            @inline(__always)
            func queryAcousticCost(_ label: Int) -> Float {
                if let row = frameCostRow, label >= 0, label < row.count {
                    return row[label]
                }
                return emissionCost(label)
            }
            let nextFrame = DecoderFrame()
            func appendEmission(
                hypothesis: SearchHypothesis,
                sourceToken: DecoderToken,
                arc: FSTArc,
                adaptiveBeam: Float,
                nextCutoff: inout Float
            ) throws {
                let label = arc.inputLabel
                let acousticCost = queryAcousticCost(label)
                let usePrelMargin = prelMarginEnabled
                if faithfulExpand {
                    let preLM = hypothesis.cost + acousticCost
                        + arc.weight
                    if arcTraceFrame == frame {
                        fputs("ARC f=\(frame) src=\(hypothesis.state)/"
                            + "\(hypothesis.lmGraphState.first) "
                            + "il=\(arc.inputLabel) ol=\(arc.outputLabel) "
                            + "dest=\(arc.destination) "
                            + "w=\(arc.weight) ac=\(acousticCost) "
                            + "pre=\(preLM) s9=\(nextCutoff)\n", stderr)
                    }
                    if preLM - smallLmPruneBeamDiff > nextCutoff {
                        expandCut += 1
                        if arcTraceFrame == frame {
                            fputs("ARC   cut\n", stderr)
                        }
                        return
                    }
                } else if !noEmitSkip, usePrelMargin,
                   hypothesis.cost + acousticCost + arc.weight
                    - smallLmPruneBeamDiff > nextCutoff {
                    if lmDebug && frame == 16 && hypothesis.state == 1,
                       arc.inputLabel >= 1000 {
                        let unit = acoustic.unitForLabel(arc.inputLabel) ?? -1
                        fputs("skip arc i=\(arc.inputLabel) "
                            + "unit=\(unit) ac=\(acousticCost) "
                            + "cost=\(hypothesis.cost) next=\(nextCutoff)\n",
                            stderr)
                    }
                    // RNN arc weights are non-negative (captured 3.9..15.4);
                    // the Gneg/acoustic lower bound already exceeds the
                    // cutoff, so skip the neural lookup.
                    return
                }
                expandArcs += 1
                guard let lmAdvance = try advanceLMState(
                    hypothesis: hypothesis,
                    output: arc.outputLabel
                ) else {
                    expandLmNil += 1
                    return
                }
                if let lmTraceFrame, lmTraceFrame == frame {
                    fputs("LMQ f=\(frame) src=\(hypothesis.state) "
                        + "cost=\(hypothesis.cost) il=\(arc.inputLabel) "
                        + "ol=\(arc.outputLabel) dest=\(arc.destination) "
                        + "w=\(arc.weight) lm=\(lmAdvance.cost) "
                        + "ac=\(acousticCost) s9=\(nextCutoff)\n", stderr)
                }
                var pendingText = hypothesis.lmPendingText
                let boundary = isBoundary(arc.outputLabel)
                if boundary {
                    if traceEnabled && traceFullHistograms {
                        lmTrace.append([
                            "stage": "emit",
                            "segment": pendingText,
                            "labels": [],
                            "output": arc.outputLabel,
                        ])
                    }
                    pendingText = ""
                } else if arc.outputLabel > 0 {
                    pendingText += display(output: arc.outputLabel)
                }
                // Runtime ProcessEmitting cost update (disassembly 0x3f2870-
                // 0x3f2894): s11 = composed arc weight (= graph g + LM W, the
                // single float the compose FST bakes in), s10 = acoustic,
                // s0 = prev token cost; s13 = fadd(s10,s0)=acoustic+prev;
                // s0 = fadd(s11,s13)=arcWeight+(acoustic+prev).  Local splits
                // g and W, so it MUST precombine (g+W) into one float first
                // (same order the compose does) and then add (acoustic+prev);
                // otherwise a different association accrues ulp drift that
                // flips first-pass frontier near-ties on long audio (LibriSpeech
                // 2094 name/neck).
                let combinedArcCost = arc.weight + lmAdvance.cost
                let cost = combinedArcCost + (acousticCost + hypothesis.cost)
                let delta = acousticCost + arc.weight + lmAdvance.cost
                if delta < expandMinDelta { expandMinDelta = delta }
                if delta > expandMaxDelta { expandMaxDelta = delta }
                if faithfulExpand {
                    if cost == Float.infinity {
                        expandCut += 1
                        return
                    }
                    // The runtime only inserts an emission whose total
                    // (token+acoustic+graph+LM) is inside the frame's running
                    // cutoff s9; above it the arc is dropped before the s9
                    // update.  Verified on 0007 frame 16: arcs 1040..2040 are
                    // inserted while s9 was still loose, then s9 tightens to
                    // -15.9886 (via 2040 = -31.9886+16) and the subsequent
                    // 2160/2792/3180 (-11.86/-12.05/-13.73) are rejected.
                    if cost > nextCutoff {
                        expandCut += 1
                        return
                    }
                    if cost + adaptiveBeam < nextCutoff {
                        nextCutoff = cost + adaptiveBeam
                    }
                } else {
                    if (!noCut && cost > nextCutoff)
                        || cost == Float.infinity {
                        expandCut += 1
                        return
                    }
                    if !absoluteCut, tightExpand,
                       cost + adaptiveBeam < nextCutoff {
                        nextCutoff = cost + adaptiveBeam
                    }
                }
                let appendedHistory = HistoryNode(
                    previous: hypothesis.history,
                    label: label,
                    output: (arc.outputLabel == 0
                        || classMarkers.contains(arc.outputLabel))
                        ? nil : arc.outputLabel
                )
                let candidate = SearchHypothesis(
                    state: arc.destination,
                    cost: cost,
                    searchCost: hypothesis.searchCost
                        + acousticCost + lmAdvance.cost,
                    acousticCost: hypothesis.acousticCost + acousticCost,
                    graphCost: hypothesis.graphCost
                        + arc.weight + lmAdvance.cost,
                    lmCost: hypothesis.lmCost + lmAdvance.cost,
                    history: appendedHistory,
                    lmMark: boundary
                        ? appendedHistory
                        : hypothesis.lmMark,
                    lmState: lmAdvance.lmState,
                    lmGraphState: lmAdvance.graphState,
                    lmPendingText: pendingText,
                    lastLabel: label,
                    statePath: traceEnabled
                        ? hypothesis.statePath + [arc.destination]
                        : []
                )
                var changed = false
                var emissionCreated = false
                let target = findOrAddToken(
                    frame: nextFrame,
                    key: candidate.key,
                    hypothesis: candidate,
                    changed: &changed,
                    created: &emissionCreated
                )
                if emissionCreated { target.closurePending = true }
                if changed { expandInserted += 1 }
                traceState(frame, arc.destination)
                sourceToken.links.append(
                    DecoderForwardLink(
                        target: target,
                        inputLabel: label,
                        outputLabel: arc.outputLabel,
                        graphCost: combinedArcCost,
                        acousticCost: acousticCost,
                        lmCost: lmAdvance.cost,
                        gnegCost: lmAdvance.gnegCost
                    )
                )
                _ = target
            }

            var eligible = frameTokens.filter {
                $0.0.cost <= currentCutoff.cutoff
            }
            eligibleSnapshot = eligible.count
            currentCutoffSnapshot = currentCutoff.cutoff
            if !noSortTokens {
                eligible.sort { $0.0.cost < $1.0.cost }
            }
            let noCut = noExpandCut
            // Disassembly (ProcessEmitting 0x3f214c/0x3f272c) shows the
            // expansion comparison against GetCutoffHelper's return value.
            // The runtime's token costs are normalised (its cutoffs sit ~16
            // above a near-zero best), so the absolute form is still under
            // study; the beam-delta tightening remains the measured default
            // (174/200) and the absolute rule is opt-in for experiments.
            let absoluteCut = absoluteExpandCut
            // Captured ProcessEmitting deltas (0x3f29a8): every arc check is
            // cost + 16.0 where 16.0 is the asset's beam; s9 only decreases
            // across a frame (global next-cutoff).  APPLE_ASR_EXPAND_BEAM
            // overrides.
            let expandDelta: Float = expandBeamOverride ?? beam
            let tightExpand = true
            // Disassembly (0x3f2580): the arc cutoff is reset to +inf for
            // each source token and only lowered by that token's own
            // arc+adaptive_beam; tokens are pruned globally beforehand by
            // GetCutoffHelper.  (APPLE_ASR_GLOBAL_EXPAND_CUT restores the old
            // global variant for comparison.)
            var sharedCutoff = Float.infinity
            if absoluteCut { sharedCutoff = currentCutoff.cutoff }
            if globalExpandCut || globalCutEnv, !absoluteCut, tightExpand,
               let bestHypothesis = currentCutoff.bestToken?.hypothesis {
                for arc in graph.arcs(state: bestHypothesis.state)
                    where arc.inputLabel != 0 {
                    let acousticCost = queryAcousticCost(arc.inputLabel)
                    let weight = bestHypothesis.cost
                        + acousticCost + arc.weight
                    if weight + expandDelta < sharedCutoff {
                        sharedCutoff = weight + expandDelta
                    }
                }
            }
            if lmDebug && frame == 16 {
                for h in hypotheses.prefix(30) {
                    fputs("elig f16 state=\(h.state) cost=\(h.cost) "
                        + "cutoff=\(currentCutoff.cutoff) "
                        + "inEligible=\(h.cost <= currentCutoff.cutoff) "
                        + "srcFound=true\n", stderr)
                }
            }
            var lastExpansionCutoff: Float = .infinity
            if faithfulExpand {
                // Runtime order: frame list order, one frame-global cutoff
                // seeded with decoder[+0x108] (500.0), adaptive beam from
                // GetCutoffHelper.
                var nextCutoff: Float = appleASRCachedEnvironment[
                    "APPLE_ASR_FAITHFUL_SEED"
                ] == "cutoff" ? currentCutoff.cutoff : 500.0
                // The runtime's token list is ordered best-cost-first: the
                // captured ProcessEmitting(15) records for 0007 enumerate the
                // sources in exactly ascending cost (-32.026, -28.112,
                // -24.796, ...), which fixes the order in which the running
                // cutoff s9 tightens.  Sort with a stable insertion tiebreak.
                // The runtime walks its token list in insertion order; the
                // captured pre_count(17) order matches our list reversed
                // (head-first -> oldest first) exactly, and the f16/f17
                // emission records follow that same order.
                let perTokenSeed = appleASRCachedEnvironment[
                    "APPLE_ASR_PER_TOKEN_SEED"
                ] != nil
                let adaptiveOverride = appleASRCachedEnvironment[
                    "APPLE_ASR_ADAPTIVE_OVERRIDE"
                ].flatMap { Float($0) }
                if let adaptiveOverride {
                    currentCutoff = FrontierCutoff(
                        cutoff: currentCutoff.cutoff,
                        adaptiveBeam: adaptiveOverride,
                        limitingConstraint: currentCutoff.limitingConstraint,
                        bestToken: currentCutoff.bestToken
                    )
                }
                // Runtime HashList order (gap 6): ProcessEmitting walks the
                // frame's hash chain ([decoder+8], via item->tail), not any
                // insertion order — this fixes the s9 evolution order.
                var orderedSources: [(SearchHypothesis, DecoderToken)] = []
                if hashOrderEnabled {
                    var hashWalk = sourceFrame.hashHead
                    while let token = hashWalk {
                        orderedSources.append((token.hypothesis, token))
                        hashWalk = token.hashNext
                    }
                } else {
                    orderedSources = frameTokens.reversed()
                }
                // ProcessEmitting pre-pass (0x3f24b8..0x3f26b0): the
                // running insertion cutoff s9 is seeded from the caller's
                // best-token struct ([sp+0xc0]) — the token GetCutoffHelper
                // reported first in its HASH-LIST walk order (see
                // frontierCutoff's comment) — with
                //   min(decoder[+0x108]=500,
                //       min over that token's arcs of tokenCost + arcWeight
                //       + acoustic(ilabel) + LM(olabel) + adaptiveBeam).
                // Verified: 0007 f24 -52.5297 (word arc of the -52.53 token)
                // + 28.4412 = -24.0884; f19 -37.9936 + 28.539 = -9.4546;
                // f17 -27.3459 + 25.1279 = -2.218.  With orderedSources now
                // in hash order, this first-minimum re-scan IS the
                // GetCutoffHelper tie-break (0039 f16 seed 1.381 via
                // state-0's blank; f17 seed -16.003 via state-10551's
                // blank).  The LM lookups in this pass create RNN states
                // exactly like the runtime's.
                var seedToken: SearchHypothesis?
                var seedCost = Float.infinity
                for source in orderedSources {
                    if source.0.cost < seedCost {
                        seedCost = source.0.cost
                        seedToken = source.0
                    }
                }
                if let best = seedToken {
                    // 0x3f2400: the pre-pass skips ilabel==0 (epsilon) arcs;
                    // only emitting arcs feed the seed (they are also the ones
                    // that hit the LM).
                    for arc in graph.arcs(state: best.state)
                        where arc.inputLabel != 0 {
                        // 0x3f2440: the per-state arc lists used by the
                        // pre-pass and the emission loop are filtered to
                        // acoustic <= decoder[+0x108] (500), which keeps only
                        // the frame's top labels out of the 1.7M-arc hubs.
                        let acousticSeed = queryAcousticCost(arc.inputLabel)
                        if acousticSeed > 500 { continue }
                        var lmCost: Float = 0
                        if arc.outputLabel != 0 {
                            guard let advance = try advanceLMState(
                                hypothesis: best,
                                output: arc.outputLabel
                            ) else { continue }
                            lmCost = advance.cost
                        }
                        let candidate = best.cost + arc.weight
                            + acousticSeed + lmCost
                            + currentCutoff.adaptiveBeam
                        if candidate < nextCutoff { nextCutoff = candidate }
                    }
                }
                for source in orderedSources
                    where source.0.cost <= currentCutoff.cutoff {
                    let hypothesis = source.0
                    let sourceToken = source.1
                    var tokenCutoff: Float = perTokenSeed ? .infinity
                        : nextCutoff
                    if arcTraceFrame == frame, hypothesis.state <= 3 {
                        fputs("SRC f=\(frame) state=\(hypothesis.state) "
                            + "lm=\(hypothesis.lmGraphState.first) "
                            + "cost=\(hypothesis.cost) found=true "
                            + "arcs=\(emissionArcs(state: hypothesis.state).count) "
                            + "raw=\(graph.arcs(state: hypothesis.state).count)\n",
                            stderr)
                    }
                    let pendingUnit = unitFilterExpand
                        ? acoustic.unitForLabel(hypothesis.lastLabel) : nil
                    // GetArcs has a branch (0x3f0ab8) that appends two
                    // synthetic self-loop arcs, guarded by [this+0x105]==1.
                    // Captured GetArcs(1,-1) returns exactly the graph's 7742
                    // arcs, so the flag is 0 in this decoder and no synthetic
                    // arcs are appended.
                    var loopArcs: [FSTArc] = []
                    if syntheticLoops {
                        loopArcs = [FSTArc(destination: hypothesis.state,
                                           inputLabel: 1, outputLabel: 0,
                                           weight: 0)]
                        if hypothesis.lastLabel > 0 {
                            loopArcs.append(FSTArc(
                                destination: hypothesis.state,
                                inputLabel: hypothesis.lastLabel,
                                outputLabel: 0, weight: 0))
                        }
                    }
                    for arc in emissionArcs(state: hypothesis.state) {
                        if let pendingUnit, pendingUnit != 0,
                           let arcUnit = acoustic.unitForLabel(
                               arc.inputLabel),
                           arcUnit != pendingUnit, arcUnit != 0 {
                            continue
                        }
                        // ProcessEmitting iterates the per-state arc list
                        // that 0x3f2440 filtered to acoustic <= 500
                        // (decoder[+0x108]); arcs outside the frame's top
                        // labels never reach the LM.
                        if queryAcousticCost(arc.inputLabel) > 500 { continue }
                        try appendEmission(
                            hypothesis: hypothesis,
                            sourceToken: sourceToken,
                            arc: arc,
                            adaptiveBeam: currentCutoff.adaptiveBeam,
                            nextCutoff: &tokenCutoff
                        )
                    }
                    for arc in loopArcs {
                        if let pendingUnit, pendingUnit != 0,
                           let arcUnit = acoustic.unitForLabel(
                               arc.inputLabel),
                           arcUnit != pendingUnit, arcUnit != 0 {
                            continue
                        }
                        try appendEmission(
                            hypothesis: hypothesis,
                            sourceToken: sourceToken,
                            arc: arc,
                            adaptiveBeam: currentCutoff.adaptiveBeam,
                            nextCutoff: &tokenCutoff
                        )
                    }
                    if tokenCutoff < nextCutoff {
                        nextCutoff = tokenCutoff
                    }
                    if appleASRCachedEnvironment[
                        "APPLE_ASR_KEYDUMP"
                    ] != nil, frame <= 1 {
                        fputs("T \(frame) state=\(hypothesis.state) "
                            + "lm=\(hypothesis.lmGraphState.first)"
                            + "/\(hypothesis.lmGraphState.second) "
                            + "cost=\(hypothesis.cost) "
                            + "after=\(nextCutoff)\n", stderr)
                    }
                }
                lastExpansionCutoff = nextCutoff
            } else if globalExpandCut || globalCutEnv {
                var nextCutoff = sharedCutoff
                for source in eligible {
                    let hypothesis = source.0
                    let sourceToken = source.1
                    for arc in graph.arcs(state: hypothesis.state)
                        where arc.inputLabel != 0 {
                        try appendEmission(
                            hypothesis: hypothesis,
                            sourceToken: sourceToken,
                            arc: arc,
                            adaptiveBeam: expandDelta,
                            nextCutoff: &nextCutoff
                        )
                    }
                }
            } else {
                for source in eligible {
                    let hypothesis = source.0
                    let sourceToken = source.1
                    var nextCutoff = sharedCutoff
                    for arc in graph.arcs(state: hypothesis.state)
                        where arc.inputLabel != 0 {
                        try appendEmission(
                            hypothesis: hypothesis,
                            sourceToken: sourceToken,
                            arc: arc,
                            adaptiveBeam: expandDelta,
                            nextCutoff: &nextCutoff
                        )
                    }
                }
            }
            // The runtime graph itself contains the blank arc: GetArcs on the
            // start state returns {ilabel=1, olabel=0, nextstate=start}.  So
            // no manual blank self-loop is needed; every frame consumes a
            // real TLG arc.
            let expansionFinished = ProcessInfo.processInfo.systemUptime
            timing["expand", default: 0] +=
                expansionFinished - sectionStarted
            let pendingCount = nextFrame.tokensByKey.count
            if appleASRCachedEnvironment[
                "APPLE_ASR_KEYDUMP"
            ] != nil, frame >= 0, frame <= 40 {
                var dumpToken = nextFrame.head
                while let item = dumpToken {
                    fputs("P \(frame) \(item.hypothesis.state) "
                        + "\(item.hypothesis.lmGraphState.first) "
                        + "\(item.hypothesis.lmGraphState.second) "
                        + "\(item.hypothesis.cost) "
                        + "\(item.hypothesis.lmCost) "
                        + "\(item.hypothesis.acousticCost) "
                        + "\(item.hypothesis.graphCost)\n", stderr)
                    dumpToken = item.nextInFrame
                }
            }
            let pendingTextCounts: [String: Int]
            if traceEnabled && traceFullHistograms {
                var counts: [String: Int] = [:]
                var pendingToken = nextFrame.head
                while let item = pendingToken {
                    counts[
                        renderText(item.hypothesis.history),
                        default: 0
                    ] += 1
                    pendingToken = item.nextInFrame
                }
                pendingTextCounts = counts
            } else {
                pendingTextCounts = [:]
            }
            let workSortFinished = ProcessInfo.processInfo.systemUptime
            timing["work_sort", default: 0] +=
                workSortFinished - expansionFinished
            var closureCandidateBound: Float? = nil
            if closureFrameCut {
                closureCandidateBound = frontierCutoff(
                    frame: nextFrame
                ).map { $0.cutoff + beamDelta }
            }
            try processNonemitting(
                frame: nextFrame,
                bound: faithfulExpand ? lastExpansionCutoff : nil,
                candidateBound: closureCandidateBound
            )
            if appleASRCachedEnvironment[
                "APPLE_ASR_KEYDUMP"
            ] != nil, frame >= 0, frame <= 40 {
                var qToken = nextFrame.head
                while let item = qToken {
                    fputs("Q \(frame) \(item.hypothesis.state) "
                        + "\(item.hypothesis.lmGraphState.first) "
                        + "\(item.hypothesis.lmGraphState.second) "
                        + "\(item.hypothesis.cost)\n", stderr)
                    qToken = item.nextInFrame
                }
            }
            guard let cutoff = frontierCutoff(frame: nextFrame) else {
                break
            }
            var frontierTotal = 0
            var frontierKept = 0
            var frontierWalk = nextFrame.head
            while let walkToken = frontierWalk {
                frontierTotal += 1
                if walkToken.hypothesis.cost <= cutoff.cutoff {
                    frontierKept += 1
                }
                frontierWalk = walkToken.nextInFrame
            }
            if let range = frontierDumpFrames, range.contains(frame) {
                var survivedCount = 0
                var walkS = nextFrame.head
                while let t = walkS {
                    if t.survived { survivedCount += 1 }
                    walkS = t.nextInFrame
                }
                fputs("FRCUT \(frame) \(cutoff.cutoff) "
                    + "\(cutoff.adaptiveBeam) \(frontierTotal) "
                    + "\(frontierKept) survived=\(survivedCount)\n", stderr)
                var walk = nextFrame.head
                while let token = walk {
                    let hist = token.hypothesis.lmState.history
                        .suffix(6).map(String.init).joined(separator: ",")
                    fputs("FR \(frame) \(token.hypothesis.state) "
                        + "\(token.hypothesis.cost) "
                        + "\(token.hypothesis.lmGraphState.first) "
                        + "\(hist) last=\(token.hypothesis.lastLabel)\n",
                        stderr)
                    walk = token.nextInFrame
                }
            }
            guard let bestToken = cutoff.bestToken else {
                break
            }
            if appleASRCachedEnvironment[
                "APPLE_ASR_KEYDUMP"
            ] != nil {
                var hashToken = sourceFrame.hashHead
                while let current = hashToken {
                    let key = hashKey(
                        state: current.hypothesis.state,
                        composeState: composeStateIds[
                            current.hypothesis.lmGraphState] ?? -1
                    )
                    fputs("KH \(frame) \(key) "
                        + "\(current.hypothesis.state) "
                        + "\(current.hypothesis.lmGraphState.first)/"
                        + "\(current.hypothesis.lmGraphState.second) "
                        + "\(current.hypothesis.cost)\n", stderr)
                    hashToken = current.hashNext
                }
            }
            if appleASRCachedEnvironment[
                "APPLE_ASR_KEYDUMP"
            ] != nil {
                for h in hypotheses {
                    fputs("K \(frame) \(h.state) "
                        + "\(h.lmGraphState.first) "
                        + "\(h.lmGraphState.second) "
                        + "\(h.cost)\n", stderr)
                }
            }
            if expandDebug, appleASRCachedEnvironment[
                "APPLE_ASR_KEYDUMP"
            ] != nil || (frame >= 15 && frame <= 20) {
                var lmStates = Set<Int>()
                var graphStates = Set<Int>()
                for h in hypotheses {
                    graphStates.insert(h.state)
                    lmStates.insert(h.lmGraphState.first &* 7919
                        &+ h.lmGraphState.second)
                }
                var stateList = Set<Int>()
                for h in hypotheses { stateList.insert(h.state) }
                let sortedStates = stateList.sorted().map(String.init)
                    .joined(separator: ",")
                fputs("keys frame=\(frame) tokens=\(hypotheses.count) "
                    + "graphStates=\(graphStates.count) "
                    + "lmStates=\(lmStates.count) states=\(sortedStates)\n",
                    stderr)
            }
            if expandDebug {
                var nextCount = 0
                var walkCount = nextFrame.head
                while let walkToken = walkCount {
                    nextCount += 1
                    walkCount = walkToken.nextInFrame
                }
                let scoreDelta = (lm?.modelScoreCalls ?? 0)
                    - scoreCallsBefore
                fputs("expand frame=\(frame) scores=\(scoreDelta) "
                    + "source=\(hypotheses.count) "
                    + "eligible=\(eligibleSnapshot) cutoff=\(currentCutoffSnapshot) "
                    + "arcs=\(expandArcs) lmNil=\(expandLmNil) "
                    + "cut=\(expandCut) inserted=\(expandInserted) "
                    + "next=\(nextCount) cutoff=\(sharedCutoff) "
                    + "nilReject=\(nilReject) nilMapped=\(nilMapped) "
                    + "nilRnn=\(nilRnnState) nilBigG=\(nilBigG) "
                    + "deltaMin=\(expandMinDelta) deltaMax=\(expandMaxDelta)\n", stderr)
            }
            if traceEnabled {
                frameTrace.append([
                    "frame": frame,
                    "pending": pendingCount,
                    "best_state": bestToken.hypothesis.state,
                    "best_cost": bestToken.hypothesis.cost,
                    "best_text": renderText(bestToken.hypothesis.history),
                    "best_has_final": finalClosure(
                        bestToken.hypothesis.state
                    ) != nil,
                    "frontier_cutoff": cutoff.cutoff,
                    "expansion_cutoff": lastExpansionCutoff,
                    "adaptive_beam": cutoff.adaptiveBeam,
                    "frontier_limit": cutoff.limitingConstraint,
                    "frontier_total": frontierTotal,
                    "frontier_kept": frontierKept,
                    "top_labels": top.map(\.1),
                    "top_token_names": top.map {
                        $0.1 < tokens.count ? tokens[$0.1] : ""
                    },
                    "active_arc_counts": [
                        "1258": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 1258).count
                        },
                        "1259": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 1259).count
                        },
                        "784": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 784).count
                        },
                        "785": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 785).count
                        },
                        "8168": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 8168).count
                        },
                        "8169": hypotheses.reduce(0) {
                            $0 + arcs(state: $1.state, label: 8169).count
                        },
                    ],
                    "pending_text_histogram": pendingTextCounts.sorted {
                        if $0.value == $1.value { return $0.key < $1.key }
                        return $0.value > $1.value
                    }.prefix(12).map {
                        ["text": $0.key, "count": $0.value] as [String: Any]
                    },
                ])
            }

            let closureFinished = ProcessInfo.processInfo.systemUptime
            timing["closure_records", default: 0] +=
                closureFinished - workSortFinished
            typealias ActiveRecord = (
                Float,
                Int,
                Float,
                SearchKey,
                SearchHypothesis
            )
            var records: [ActiveRecord] = []
            var activeSerial = 0
            var activeToken = nextFrame.head
            while let token = activeToken {
                if token.hypothesis.cost <= cutoff.cutoff {
                    token.survived = true
                    records.append(
                        (
                            token.hypothesis.searchCost,
                            activeSerial,
                            token.hypothesis.cost,
                            token.hypothesis.key,
                            token.hypothesis
                        )
                    )
                }
                activeSerial += 1
                activeToken = token.nextInFrame
            }
            if traceEnabled {
                records.sort {
                    $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1)
                }
            }
            var recordTextStats: [String: (Int, Float, Float)] = [:]
            if traceEnabled && traceFullHistograms {
                for record in records {
                    let text = renderText(record.4.history)
                    if let current = recordTextStats[text] {
                        recordTextStats[text] = (
                            current.0 + 1,
                            min(current.1, record.0),
                            min(current.2, record.2)
                        )
                    } else {
                        recordTextStats[text] = (1, record.0, record.2)
                    }
                }
            }
            let recordsSortFinished = ProcessInfo.processInfo.systemUptime
            timing["records_sort", default: 0] +=
                recordsSortFinished - closureFinished
            // Kaldi's PruneTokensForFrame physically deletes cut-off tokens
            // on the decoder's prune interval (config prune-interval=10);
            // captured 0007 frame lists drop such tokens exactly on those
            // boundaries (e.g. the (state 610, cost 8.41) token inserted at
            // frame 19 is gone from the frame-20 list, while frames 16-19
            // keep tokens above their beam).
            if (frame + 1) % pruneInterval == 0 {
                var keptToken = nextFrame.head
                var previousKept: DecoderToken?
                var keptHead: DecoderToken?
                while let current = keptToken {
                    let following = current.nextInFrame
                    if current.survived {
                        if let previousKept {
                            previousKept.nextInFrame = current
                        } else {
                            keptHead = current
                        }
                        previousKept = current
                    } else {
                        nextFrame.tokensByKey.removeValue(
                            forKey: current.hypothesis.key)
                    }
                    keptToken = following
                }
                if let previousKept { previousKept.nextInFrame = nil }
                nextFrame.head = keptHead
                nextFrame.tail = previousKept
            }
            let active: [SearchHypothesis] = records.map { $0.4 }
            let activeKeyDump: [[Any]] = active.map {
                [$0.state, $0.lmGraphState.first,
                 $0.lmGraphState.second, $0.cost]
            }
            guard !active.isEmpty else { break }
            if progressDebug, frame % 10 == 0 {
                fputs(
                    "frame=\(frame) pending=\(pendingCount) "
                        + "records=\(records.count) active=\(active.count)\n",
                    stderr
                )
            }
            if progressDebug, frame == 0 {
                for hypothesis in active.prefix(60) {
                    fputs(
                        "tok label=\(hypothesis.lastLabel) "
                            + "cost=\(hypothesis.cost) "
                            + "lm=\(hypothesis.lmState.lm1)/"
                            + "\(hypothesis.lmState.lm2)/"
                            + "\(hypothesis.lmState.lm3)\n",
                        stderr
                    )
                }
            }
            hypotheses = active
            // APPLE_ASR_SEGMENT_TRACE: per-frame best-path segmentation state
            // (utterance-detection research, §3.13/§7.1).  The runtime calls
            // BasicEndPointer::evalEndPoint(wordCount, silFrames,
            // totalFrames) every AM row; its inputs come from
            // PartialTraceback's walk of the best token's history.  Dump the
            // candidate quantities here for alignment against the captured
            // traces (utt-*.jsonl; runtime row F == local frame F-1).
            if appleASRCachedEnvironment[
                "APPLE_ASR_SEGMENT_TRACE"] != nil,
               let best = active.min(by: { $0.cost < $1.cost }) {
                var words = 0
                var backNonSil = 0
                var backWord = 0
                var tailLabels: [Int] = []
                var sawNonSil = false
                var sawWord = false
                var node = best.history
                while let current = node, tailLabels.count < 64 {
                    let tid = current.label
                    // First-pass model (§3.11): phone = (tid+1)/2; the
                    // silence phone set includes the sil* family (phones.txt
                    // sil=1, sil_B/E/I/S=2-5); tid 0 = no arc.
                    let phone = (tid + 1) / 2
                    let isSil = tid == 0 || (1...5).contains(phone)
                    tailLabels.append(tid)
                    if !sawNonSil {
                        if !isSil { sawNonSil = true } else { backNonSil += 1 }
                    }
                    if !sawWord {
                        if current.output != nil && current.output != 0 {
                            sawWord = true
                        } else {
                            backWord += 1
                        }
                    }
                    if let output = current.output, output != 0 {
                        words += 1
                    }
                    node = current.previous
                }
                if !sawNonSil { backNonSil = best.history?.count ?? 0 }
                if !sawWord { backWord = best.history?.count ?? 0 }
                fputs(
                    "SEG frame=\(frame + 1) cost=\(best.cost) "
                        + "words=\(words) backNonSil=\(backNonSil) "
                        + "backWord=\(backWord) "
                        + "tail=\(tailLabels.reversed())\n",
                    stderr
                )
            }
            // Utterance-detection driver (§3.13): the runtime's
            // decodeNextFrames evaluates BasicEndPointer::evalEndPoint
            // every AM row with (wordCount, silFrames, totalFrames) from
            // PartialTraceback's walk of the best token.  silFrames =
            // trailing history nodes whose tid maps to a silence phone
            // (validated 156/156 rows against traces/utt-long3.jsonl,
            // including the fire region).  Returning false stops the frame
            // loop at the current row (segment boundary).
            if let segmentOnFrame,
               let best = active.min(by: { $0.cost < $1.cost }) {
                let sil = trailingSilenceNodes(best.history)
                if !segmentOnFrame(frame + 1, sil) {
                    segmentStoppedAt = frame + 1
                    break
                }
            }
            activeFrames.append(nextFrame)
            // Apple big-LM increments the processed-frame counter before
            // testing this modulo and prunes after ProcessNonemitting.
            if (frame + 1) % pruneInterval == 0 {
                _ = pruneActiveTokens(
                    frames: activeFrames,
                    currentFramePlusOne: activeFrames.count - 1
                )
            }
            let mergeFinished = ProcessInfo.processInfo.systemUptime
            timing["merge", default: 0] +=
                mergeFinished - recordsSortFinished
            timing["frames", default: 0] += 1
            sectionStarted = mergeFinished
            if traceEnabled {
                var textCounts: [String: Int] = [:]
                if traceFullHistograms {
                    for hypothesis in active {
                        textCounts[
                            renderText(hypothesis.history),
                            default: 0
                        ] += 1
                    }
                }
                let activeTextHistogram = textCounts.sorted {
                    if $0.value == $1.value { return $0.key < $1.key }
                    return $0.value > $1.value
                }.prefix(20).map {
                    ["text": $0.key, "count": $0.value] as [String: Any]
                }
                let activeTop = active.enumerated()
                    .sorted {
                        $0.element.cost < $1.element.cost
                            || (
                                $0.element.cost == $1.element.cost
                                && $0.offset < $1.offset
                            )
                    }
                    .prefix(20).map {
                        [
                            "state": $0.element.state,
                            "cost": jsonFloat($0.element.cost),
                            "search_cost": jsonFloat($0.element.searchCost),
                            "text": renderText($0.element.history),
                            "labels": Array(
                                historyLabels($0.element.history).suffix(4)
                            ),
                            "outputs": Array(
                                historyOutputs($0.element.history).suffix(8)
                            ),
                            "lm_words": Array(
                                contextWords($0.element.lmState)
                            ),
                            "graph_cost": $0.element.graphCost,
                            "lm_cost": $0.element.lmCost,
                            "states": Array($0.element.statePath.suffix(8)),
                        ] as [String: Any]
                    }
                let arcCounts: [String: Int] = [
                    "1258": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 1258).count
                    },
                    "1259": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 1259).count
                    },
                    "784": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 784).count
                    },
                    "785": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 785).count
                    },
                    "8168": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 8168).count
                    },
                    "8169": active.reduce(0) {
                        $0 + arcs(state: $1.state, label: 8169).count
                    },
                ]
                let recordHistogram = recordTextStats.sorted {
                    if $0.value.1 == $1.value.1 {
                        return $0.key < $1.key
                    }
                    return $0.value.1 < $1.value.1
                }.prefix(24).map {
                    [
                        "text": $0.key,
                        "count": $0.value.0,
                        "min_lower_bound": $0.value.1,
                        "min_cost": $0.value.2,
                    ] as [String: Any]
                }
                let frameRecord: [String: Any] = [
                    "frame": frame,
                    "pending": pendingCount,
                    "expansion_cutoff": lastExpansionCutoff,
                    "best_state": bestToken.hypothesis.state,
                    "best_cost": bestToken.hypothesis.cost,
                    "best_text": renderText(bestToken.hypothesis.history),
                    "best_has_final": finalClosure(
                        bestToken.hypothesis.state
                    ) != nil,
                    "frontier_cutoff": cutoff.cutoff,
                    "adaptive_beam": cutoff.adaptiveBeam,
                    "frontier_limit": cutoff.limitingConstraint,
                    "frontier_total": frontierTotal,
                    "frontier_kept": frontierKept,
                    "active_keys": activeKeyDump,
                    "top_labels": top.map(\.1),
                    "top_token_names": top.map {
                        $0.1 < tokens.count ? tokens[$0.1] : ""
                    },
                    "active": active.count,
                    "active_best_state": active[0].state,
                    "active_best_cost": active[0].cost,
                    "active_best_text": renderText(
                        active[0].history
                    ),
                    "active_arc_counts": arcCounts,
                    "pending_text_histogram": pendingTextCounts.sorted {
                        if $0.value == $1.value { return $0.key < $1.key }
                        return $0.value > $1.value
                    }.prefix(12).map {
                        ["text": $0.key, "count": $0.value] as [String: Any]
                    },
                    "record_text_histogram": recordHistogram,
                    "active_text_histogram": activeTextHistogram,
                    "active_top": activeTop,
                ]
                frameTrace[frameTrace.count - 1] = frameRecord
            }
        }
        latticeFrames = activeFrames
        timing["total", default: 0] +=
            ProcessInfo.processInfo.systemUptime - started
        timing["oracle_misses"] = Double(oracleMisses)
        timing["oracle_miss_unique"] = Double(oracleMissKeys.count)
        timing["oracle_hit_unique"] = Double(oracleHitKeys.count)
        let finals = try hypotheses.compactMap { hypothesis -> TLGCandidate? in
            guard let final = finalClosure(hypothesis.state) else { return nil }
            // Full state history (suffix(4) window; the captured 0039 raw
            // final 0.421875 = QNN</s> with ctx [21179,31606,5169,461] —
            // the last four entries INCLUDING the final word, so the rolling
            // context starts from the 4-entry state history, not its last 3).
            var lmWords = hypothesis.lmState.history
            let segment = hypothesis.lmPendingText
            let trailingLMCost = try scoreCompletedText(
                segment,
                context: &lmWords
            )
            // Compose(Backoff(Gneg), RNN) Final: the runtime's final token
            // cost carries Backoff.Final + the RNN </s> score for the LM
            // state (captured at PruneForwardLinksFinal, 0x3f1430, per-state
            // weights -1.4..-2.5).  Both terms use the history *after* the
            // trailing segment.
            let finalLMCost = lmFinalEnabled
                ? try composeFinalCost(
                    graphState: hypothesis.lmGraphState.first,
                    context: lmWords
                )
                : 0
            if lm != nil, traceEnabled, traceFullHistograms {
                if traceEnabled {
                    lmTrace.append([
                        "stage": "final",
                        "segment": segment,
                        "words": Array(
                            lmWords.suffix(
                                max(
                                    0,
                                    lmWords.count
                                        - contextWords(hypothesis.lmState).count
                                )
                            )
                        ),
                        "labels": Array(
                            historyLabels(hypothesis.history).suffix(6)
                        ),
                        "context": Array(
                            contextWords(hypothesis.lmState).suffix(4)
                        ),
                        "output": 0,
                    ])
                }
            }
            return TLGCandidate(
                text: renderOutputText(hypothesis.history),
                tokens: renderOutputTokens(hypothesis.history),
                outputSymbols: historyOutputs(hypothesis.history),
                lmWords: lmWords,
                labels: historyLabels(hypothesis.history),
                cost: hypothesis.cost + final.1 + trailingLMCost
                    + finalLMCost,
                acousticCost: hypothesis.acousticCost,
                graphCost: hypothesis.graphCost + final.1,
                lmCost: hypothesis.lmCost + trailingLMCost,
                finalState: final.0
            )
        }.sorted { $0.cost < $1.cost }
        if !finals.isEmpty {
            var seen: Set<String> = []
            return finals.filter {
                seen.insert($0.text).inserted
            }.prefix(32).map { $0 }
        }
        return try hypotheses.sorted {
            $0.cost < $1.cost
        }.prefix(32).map {
            var lmWords = $0.lmState.history
            let trailingLMCost = try scoreCompletedText(
                $0.lmPendingText,
                context: &lmWords
            )
            let finalLMCost = lmFinalEnabled
                ? try composeFinalCost(
                    graphState: $0.lmGraphState.first,
                    context: lmWords
                )
                : 0
            return TLGCandidate(
                text: renderOutputText($0.history),
                tokens: renderOutputTokens($0.history),
                outputSymbols: historyOutputs($0.history),
                lmWords: lmWords,
                labels: historyLabels($0.history),
                cost: $0.cost + trailingLMCost + finalLMCost,
                acousticCost: $0.acousticCost,
                graphCost: $0.graphCost,
                lmCost: $0.lmCost + trailingLMCost,
                finalState: $0.state
            )
        }
    }
}
