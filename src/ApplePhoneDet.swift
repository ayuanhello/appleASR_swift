import Foundation

// Swift port of tools/phone_det.py — the EAR fork's word-lattice
// determinize (fst::DeterminizeLatticePhonePruned, NOTES.md §3.11).
// The Python prototype is bit-level validated against the simulator on
// 0039 (14/14 paths incl the 15th pruned) and 0011 (9/9); this port
// mirrors it statement-for-statement so the two must agree bit-exactly
// (tools/pd_dump_cmp.py checks that on the captured raw lattices).
//
// Pipeline (doEverythingWithRawLattice 0x3dc4ec):
//   Connect(raw) -> Invert -> TopSort(if needed) -> ArcSort(ilabel)
//   -> DeterminizeLatticeInsertPhones -> TopSort
//   -> DeterminizeLatticePruned (first pass, Arc output, in place)
//   -> DeterminizeLatticeDeletePhones -> TopSort
//   -> DeterminizeLatticePruned (second pass, CompactLattice output)
//   -> Connect -> TopSort(if needed) -> CreateSuperFinal
//   -> TopSortCompactLatticeIfNeeded -> w2 x(am-scale/decodable-scale)
//
// Fork deviations vs kaldi 5.4 (all binary-validated, §3.11):
//   1. EpsilonClosure does NOT sort its output; it copies the cur_subset
//      unordered_map in libc++ iteration order = REVERSE first-insertion
//      order (re-assignment does not move an entry).
//   2. MinimalToStateId never merges on a minimal_hash_ hit (the lookup
//      only feeds the KALDI_WARN); merging happens in initial_hash_.
//   3. The task queue is modern libc++'s Floyd-variant pop_heap
//      (__floyd_sift_down + __sift_up), not classic swap+sift_down.
//   4. CreateSuperFinal's no-op relaxation: a lone final state with a
//      non-One weight and no arcs also skips the superfinal.

// MARK: - LatticeWeightTpl<float> arithmetic

struct PDWeight: Equatable {
    // value1 = graph cost, value2 = acoustic cost.  `string` is nil for
    // plain lattice weights and carries the transition-id string of
    // compact-lattice weights (zero/one markers compare it too).
    var v1: Float
    var v2: Float
    var string: [Int]?

    static func lattice(_ v1: Float, _ v2: Float) -> PDWeight {
        PDWeight(v1: v1, v2: v2, string: nil)
    }

    static func latticeZero() -> PDWeight {
        PDWeight(v1: .infinity, v2: .infinity, string: nil)
    }

    static func latticeOne() -> PDWeight {
        PDWeight(v1: 0, v2: 0, string: nil)
    }

    static func compactZero() -> PDWeight {
        PDWeight(v1: .infinity, v2: .infinity, string: [])
    }

    static func compactOne() -> PDWeight {
        PDWeight(v1: 0, v2: 0, string: [])
    }
}

func pdIsZero(_ w: PDWeight) -> Bool {
    w.v1 == .infinity && w.v2 == .infinity
}

// LatticeWeightTpl::Times — Swift Float arithmetic is IEEE f32, which is
// the single-rounding equivalent of the prototype's f32(a + b).
func pdTimes(_ a: PDWeight, _ b: PDWeight) -> PDWeight {
    PDWeight(
        v1: a.v1 + b.v1,
        v2: a.v2 + b.v2,
        string: a.string
    )
}

// LatticeWeightTpl::Compare: 1 when a is better (smaller total, then
// smaller value1).
func pdCompare(_ a: PDWeight, _ b: PDWeight) -> Int {
    let f1 = a.v1 + a.v2
    let f2 = b.v1 + b.v2
    if f1 < f2 { return 1 }
    if f1 > f2 { return -1 }
    if a.v1 < b.v1 { return 1 }
    if a.v1 > b.v1 { return -1 }
    return 0
}

func pdPlus(_ a: PDWeight, _ b: PDWeight) -> PDWeight {
    pdCompare(a, b) >= 0 ? a : b
}

func pdDivide(_ a: PDWeight, _ b: PDWeight) -> PDWeight {
    let x = a.v1 - b.v1
    let y = a.v2 - b.v2
    if x.isNaN || y.isNaN || x == -.infinity || y == -.infinity {
        return PDWeight.latticeZero()
    }
    if x == .infinity || y == .infinity {
        return PDWeight.latticeZero()
    }
    return PDWeight(v1: x, v2: y, string: a.string)
}

let pdDelta: Float = 1.0 / 1024.0

func pdApproxEqual(_ a: PDWeight, _ b: PDWeight, delta: Float = pdDelta) -> Bool {
    if a.v1 == b.v1 && a.v2 == b.v2 {
        return true
    }
    let sumA = a.v1 + a.v2
    let sumB = b.v1 + b.v2
    return abs(Double(sumA) - Double(sumB)) <= Double(delta)
}

// ConvertToCost: static_cast<double>(v1) + static_cast<double>(v2).
func pdToCost(_ a: PDWeight) -> Double {
    Double(a.v1) + Double(a.v2)
}

// Compare(weight, string) used inside the determinizer: weight first,
// then the string (longer is "smaller", then lexicographic).
func pdWeightStringCompare(
    _ wa: PDWeight, _ sa: [Int],
    _ wb: PDWeight, _ sb: [Int]
) -> Int {
    let c = pdCompare(wa, wb)
    if c != 0 { return c }
    if sa == sb { return 0 }
    if sa.count > sb.count { return -1 }
    if sa.count < sb.count { return 1 }
    for (x, y) in zip(sa, sb) {
        if x < y { return -1 }
        if x > y { return 1 }
    }
    return 0
}

// MARK: - OpenFst 1.5.x property bits (fst/properties.h)

enum PDProps {
    static let kExpanded: UInt64 = 0x1
    static let kMutable: UInt64 = 0x2
    static let kError: UInt64 = 0x4
    static let kAcceptor: UInt64 = 0x10000
    static let kNotAcceptor: UInt64 = 0x20000
    static let kIDeterministic: UInt64 = 0x40000
    static let kNonIDeterministic: UInt64 = 0x80000
    static let kODeterministic: UInt64 = 0x100000
    static let kNonODeterministic: UInt64 = 0x200000
    static let kEpsilons: UInt64 = 0x400000
    static let kNoEpsilons: UInt64 = 0x800000
    static let kIEpsilons: UInt64 = 0x1000000
    static let kNoIEpsilons: UInt64 = 0x2000000
    static let kOEpsilons: UInt64 = 0x4000000
    static let kNoOEpsilons: UInt64 = 0x8000000
    static let kILabelSorted: UInt64 = 0x10000000
    static let kNotILabelSorted: UInt64 = 0x20000000
    static let kOLabelSorted: UInt64 = 0x40000000
    static let kNotOLabelSorted: UInt64 = 0x80000000
    static let kWeighted: UInt64 = 0x100000000
    static let kUnweighted: UInt64 = 0x200000000
    static let kCyclic: UInt64 = 0x400000000
    static let kAcyclic: UInt64 = 0x800000000
    static let kInitialCyclic: UInt64 = 0x1000000000
    static let kInitialAcyclic: UInt64 = 0x2000000000
    static let kTopSorted: UInt64 = 0x4000000000
    static let kNotTopSorted: UInt64 = 0x8000000000
    static let kAccessible: UInt64 = 0x10000000000
    static let kNotAccessible: UInt64 = 0x20000000000
    static let kCoAccessible: UInt64 = 0x40000000000
    static let kNotCoAccessible: UInt64 = 0x80000000000
    static let kString: UInt64 = 0x100000000000
    static let kNotString: UInt64 = 0x200000000000
    static let kWeightedCycles: UInt64 = 0x400000000000
    static let kUnweightedCycles: UInt64 = 0x800000000000

    static let kNullProperties: UInt64 =
        kAcceptor | kIDeterministic | kODeterministic
        | kNoEpsilons | kNoIEpsilons | kNoOEpsilons
        | kILabelSorted | kOLabelSorted | kUnweighted
        | kAcyclic | kInitialAcyclic | kTopSorted
        | kAccessible | kCoAccessible | kString
        | kUnweightedCycles
    static let kStaticProperties: UInt64 = kExpanded | kMutable

    static let kSetStartProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kNotAcceptor
        | kIDeterministic | kNonIDeterministic | kODeterministic
        | kNonODeterministic | kEpsilons | kNoEpsilons | kIEpsilons
        | kNoIEpsilons | kOEpsilons | kNoOEpsilons | kILabelSorted
        | kNotILabelSorted | kOLabelSorted | kNotOLabelSorted
        | kWeighted | kUnweighted | kCyclic | kAcyclic | kTopSorted
        | kNotTopSorted | kCoAccessible | kNotCoAccessible
        | kWeightedCycles | kUnweightedCycles

    static let kSetFinalProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kNotAcceptor
        | kIDeterministic | kNonIDeterministic | kODeterministic
        | kNonODeterministic | kEpsilons | kNoEpsilons | kIEpsilons
        | kNoIEpsilons | kOEpsilons | kNoOEpsilons | kILabelSorted
        | kNotILabelSorted | kOLabelSorted | kNotOLabelSorted
        | kCyclic | kAcyclic | kInitialCyclic | kInitialAcyclic
        | kTopSorted | kNotTopSorted | kAccessible | kNotAccessible
        | kWeightedCycles | kUnweightedCycles

    static let kAddStateProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kNotAcceptor
        | kIDeterministic | kNonIDeterministic | kODeterministic
        | kNonODeterministic | kEpsilons | kNoEpsilons | kIEpsilons
        | kNoIEpsilons | kOEpsilons | kNoOEpsilons | kILabelSorted
        | kNotILabelSorted | kOLabelSorted | kNotOLabelSorted
        | kWeighted | kUnweighted | kCyclic | kInitialCyclic
        | kInitialAcyclic | kTopSorted | kNotTopSorted | kNotAccessible
        | kNotCoAccessible | kNotString | kWeightedCycles
        | kUnweightedCycles

    static let kAddArcProperties: UInt64 =
        kExpanded | kMutable | kError | kNotAcceptor
        | kNonIDeterministic | kNonODeterministic | kEpsilons
        | kIEpsilons | kOEpsilons | kNotILabelSorted
        | kNotOLabelSorted | kWeighted | kCyclic | kInitialCyclic
        | kNotTopSorted | kAccessible | kCoAccessible | kWeightedCycles

    static let kSetArcProperties: UInt64 = kExpanded | kMutable | kError

    static let kDeleteStatesProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kIDeterministic
        | kODeterministic | kNoEpsilons | kNoIEpsilons | kNoOEpsilons
        | kILabelSorted | kOLabelSorted | kUnweighted | kAcyclic
        | kInitialAcyclic | kTopSorted | kUnweightedCycles

    static let kDeleteArcsProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kIDeterministic
        | kODeterministic | kNoEpsilons | kNoIEpsilons | kNoOEpsilons
        | kILabelSorted | kOLabelSorted | kUnweighted | kAcyclic
        | kInitialAcyclic | kTopSorted | kNotAccessible
        | kNotCoAccessible | kUnweightedCycles

    static let kStateSortProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kNotAcceptor
        | kIDeterministic | kNonIDeterministic | kODeterministic
        | kNonODeterministic | kEpsilons | kNoEpsilons | kIEpsilons
        | kNoIEpsilons | kOEpsilons | kNoOEpsilons | kILabelSorted
        | kNotILabelSorted | kOLabelSorted | kNotOLabelSorted
        | kWeighted | kUnweighted | kCyclic | kAcyclic | kInitialCyclic
        | kInitialAcyclic | kTopSorted | kAccessible | kNotAccessible
        | kCoAccessible | kNotCoAccessible | kWeightedCycles
        | kUnweightedCycles

    static let kArcSortProperties: UInt64 =
        kExpanded | kMutable | kError | kAcceptor | kNotAcceptor
        | kIDeterministic | kNonIDeterministic | kODeterministic
        | kNonODeterministic | kEpsilons | kNoEpsilons | kIEpsilons
        | kNoIEpsilons | kOEpsilons | kNoOEpsilons | kWeighted
        | kUnweighted | kCyclic | kAcyclic | kInitialCyclic
        | kTopSorted | kNotTopSorted | kAccessible | kNotAccessible
        | kCoAccessible | kNotCoAccessible | kString
        | kNotString | kWeightedCycles | kUnweightedCycles
}

// MARK: - Incremental property updates (vector-fst.h)

func pdSetStartProperties(_ inprops: UInt64) -> UInt64 {
    var outprops = inprops & PDProps.kSetStartProperties
    if inprops & PDProps.kAcyclic != 0 {
        outprops |= PDProps.kInitialAcyclic
    }
    return outprops
}

func pdAddStateProperties(_ inprops: UInt64) -> UInt64 {
    inprops & PDProps.kAddStateProperties
}

func pdSetFinalProperties(
    _ inprops: UInt64, oldWeight: PDWeight, newWeight: PDWeight,
    zero: PDWeight, one: PDWeight
) -> UInt64 {
    var outprops = inprops
    if oldWeight != zero && oldWeight != one {
        outprops &= ~PDProps.kWeighted
    }
    if newWeight != zero && newWeight != one {
        outprops |= PDProps.kWeighted
        outprops &= ~PDProps.kUnweighted
    }
    return outprops
        & (PDProps.kSetFinalProperties | PDProps.kWeighted
            | PDProps.kUnweighted)
}

func pdAddArcProperties(
    _ inprops: UInt64, s: Int, arc: PDArc, prevArc: PDArc?,
    zero: PDWeight, one: PDWeight
) -> UInt64 {
    var outprops = inprops
    if arc.ilabel != arc.olabel {
        outprops |= PDProps.kNotAcceptor
        outprops &= ~PDProps.kAcceptor
    }
    if arc.ilabel == 0 {
        outprops |= PDProps.kIEpsilons
        outprops &= ~PDProps.kNoIEpsilons
        if arc.olabel == 0 {
            outprops |= PDProps.kEpsilons
            outprops &= ~PDProps.kNoEpsilons
        }
    }
    if arc.olabel == 0 {
        outprops |= PDProps.kOEpsilons
        outprops &= ~PDProps.kNoOEpsilons
    }
    if let prev = prevArc {
        if prev.ilabel > arc.ilabel {
            outprops |= PDProps.kNotILabelSorted
            outprops &= ~PDProps.kILabelSorted
        }
        if prev.olabel > arc.olabel {
            outprops |= PDProps.kNotOLabelSorted
            outprops &= ~PDProps.kOLabelSorted
        }
    }
    if arc.weight != zero && arc.weight != one {
        outprops |= PDProps.kWeighted
        outprops &= ~PDProps.kUnweighted
    }
    if arc.nextstate <= s {
        outprops |= PDProps.kNotTopSorted
        outprops &= ~PDProps.kTopSorted
    }
    outprops &= (PDProps.kAddArcProperties | PDProps.kAcceptor
        | PDProps.kNoEpsilons | PDProps.kNoIEpsilons
        | PDProps.kNoOEpsilons | PDProps.kILabelSorted
        | PDProps.kOLabelSorted | PDProps.kUnweighted
        | PDProps.kTopSorted)
    if outprops & PDProps.kTopSorted != 0 {
        outprops |= PDProps.kAcyclic | PDProps.kInitialAcyclic
    }
    return outprops
}

func pdDeleteStatesProperties(_ inprops: UInt64) -> UInt64 {
    inprops & PDProps.kDeleteStatesProperties
}

func pdDeleteAllStatesProperties(
    _ inprops: UInt64, staticProps: UInt64
) -> UInt64 {
    (inprops & PDProps.kError) | PDProps.kNullProperties | staticProps
}

func pdDeleteArcsProperties(_ inprops: UInt64) -> UInt64 {
    inprops & PDProps.kDeleteArcsProperties
}

func pdInvertProperties(_ inprops: UInt64) -> UInt64 {
    var outprops: UInt64 =
        (PDProps.kExpanded | PDProps.kMutable | PDProps.kError
            | PDProps.kAcceptor | PDProps.kNotAcceptor
            | PDProps.kEpsilons | PDProps.kNoEpsilons
            | PDProps.kWeighted | PDProps.kUnweighted
            | PDProps.kWeightedCycles | PDProps.kUnweightedCycles
            | PDProps.kCyclic | PDProps.kAcyclic
            | PDProps.kInitialCyclic | PDProps.kInitialAcyclic
            | PDProps.kTopSorted | PDProps.kNotTopSorted
            | PDProps.kAccessible | PDProps.kNotAccessible
            | PDProps.kCoAccessible | PDProps.kNotCoAccessible
            | PDProps.kString | PDProps.kNotString) & inprops
    if PDProps.kIDeterministic & inprops != 0 {
        outprops |= PDProps.kODeterministic
    }
    if PDProps.kNonIDeterministic & inprops != 0 {
        outprops |= PDProps.kNonODeterministic
    }
    if PDProps.kODeterministic & inprops != 0 {
        outprops |= PDProps.kIDeterministic
    }
    if PDProps.kNonODeterministic & inprops != 0 {
        outprops |= PDProps.kNonIDeterministic
    }
    if PDProps.kIEpsilons & inprops != 0 {
        outprops |= PDProps.kOEpsilons
    }
    if PDProps.kNoIEpsilons & inprops != 0 {
        outprops |= PDProps.kNoOEpsilons
    }
    if PDProps.kOEpsilons & inprops != 0 {
        outprops |= PDProps.kIEpsilons
    }
    if PDProps.kNoOEpsilons & inprops != 0 {
        outprops |= PDProps.kNoIEpsilons
    }
    if PDProps.kILabelSorted & inprops != 0 {
        outprops |= PDProps.kOLabelSorted
    }
    if PDProps.kNotILabelSorted & inprops != 0 {
        outprops |= PDProps.kNotOLabelSorted
    }
    if PDProps.kOLabelSorted & inprops != 0 {
        outprops |= PDProps.kILabelSorted
    }
    if PDProps.kNotOLabelSorted & inprops != 0 {
        outprops |= PDProps.kNotILabelSorted
    }
    return outprops
}

// MARK: - Mutable VectorFst with faithful property tracking

struct PDArc {
    var ilabel: Int
    var olabel: Int
    var weight: PDWeight
    var nextstate: Int
}

final class PDFst {
    struct State {
        var arcs: [PDArc] = []
        var final: PDWeight? = nil
    }

    var start: Int? = nil
    var states: [State] = []
    var props: UInt64 = PDProps.kNullProperties | PDProps.kStaticProperties
    let zeroW: PDWeight
    let oneW: PDWeight

    init(weightMarks: (PDWeight, PDWeight)? = nil) {
        if let marks = weightMarks {
            zeroW = marks.0
            oneW = marks.1
        } else {
            zeroW = PDWeight.latticeZero()
            oneW = PDWeight.latticeOne()
        }
    }

    var numStates: Int { states.count }

    @discardableResult
    func addState() -> Int {
        states.append(State())
        props = pdAddStateProperties(props)
        return states.count - 1
    }

    func setStart(_ s: Int) {
        start = s
        props = pdSetStartProperties(props)
    }

    func setFinal(_ s: Int, _ weight: PDWeight) {
        let old = states[s].final
        let stored: PDWeight? = weight == zeroW ? nil : weight
        states[s].final = stored
        props = pdSetFinalProperties(
            props,
            oldWeight: old ?? zeroW,
            newWeight: stored ?? zeroW,
            zero: zeroW,
            one: oneW
        )
    }

    func final(_ s: Int) -> PDWeight {
        states[s].final ?? zeroW
    }

    func addArc(_ s: Int, _ arc: PDArc) {
        let prev = states[s].arcs.last
        states[s].arcs.append(arc)
        props = pdAddArcProperties(
            props, s: s, arc: arc, prevArc: prev, zero: zeroW, one: oneW
        )
    }

    // MutableArcIterator::SetValue (vector-fst.h): the trailing mask has
    // no kILabelSorted/kTopSorted bits, so ANY SetValue clears both.
    func setValue(_ s: Int, _ index: Int, _ arc: PDArc) {
        states[s].arcs[index] = arc
        props &= (PDProps.kSetArcProperties | PDProps.kAcceptor
            | PDProps.kNotAcceptor | PDProps.kEpsilons
            | PDProps.kNoEpsilons | PDProps.kIEpsilons
            | PDProps.kNoIEpsilons | PDProps.kOEpsilons
            | PDProps.kNoOEpsilons | PDProps.kWeighted
            | PDProps.kUnweighted)
    }

    func deleteArcs(_ s: Int) {
        states[s].arcs = []
        props = pdDeleteArcsProperties(props)
    }

    // OpenFst DeleteStates(dstates): removes the listed states, compacts
    // the survivors (relative order kept), and — critically — DROPS every
    // arc whose target was deleted (vector-fst.h: the `t != kNoStateId`
    // branch remaps, the else branch removes the arc).  Leaving dangling
    // -1 nextstates crashes the later DFS walks.
    func deleteStates(keep: [Int]) {
        if keep.isEmpty {
            states = []
            start = nil
            props = pdDeleteAllStatesProperties(
                props, staticProps: PDProps.kStaticProperties)
            return
        }
        var newId = [Int](repeating: -1, count: states.count)
        for (new, old) in keep.enumerated() {
            newId[old] = new
        }
        var kept: [State] = []
        kept.reserveCapacity(keep.count)
        for old in keep {
            var state = states[old]
            var arcs: [PDArc] = []
            arcs.reserveCapacity(state.arcs.count)
            for arc in state.arcs {
                let target = newId[arc.nextstate]
                guard target >= 0 else { continue }
                arcs.append(PDArc(
                    ilabel: arc.ilabel,
                    olabel: arc.olabel,
                    weight: arc.weight,
                    nextstate: target))
            }
            state.arcs = arcs
            kept.append(state)
        }
        states = kept
        if let currentStart = start {
            start = newId[currentStart]
        }
        props = pdDeleteStatesProperties(props)
    }

    func deleteAllStates() {
        states = []
        start = nil
        props = pdDeleteAllStatesProperties(
            props, staticProps: PDProps.kStaticProperties)
    }
}

func pdStableSorted<T>(_ items: [T], by areInIncreasingOrder: (T, T) -> Bool)
    -> [T] {
    var indexed = items.enumerated().map { ($0.offset, $0.element) }
    indexed.sort { lhs, rhs in
        if areInIncreasingOrder(lhs.1, rhs.1) { return true }
        if areInIncreasingOrder(rhs.1, lhs.1) { return false }
        return lhs.0 < rhs.0
    }
    return indexed.map { $0.1 }
}

// MARK: - DfsVisit / TopSort / StateSort / Connect / ArcSort / Invert

protocol PDfsVisitor: AnyObject {
    func initVisit(_ fst: PDFst)
    @discardableResult func initState(_ s: Int, _ root: Int) -> Bool
    @discardableResult func treeArc(_ s: Int, _ arc: PDArc) -> Bool
    @discardableResult func backArc(_ s: Int, _ arc: PDArc) -> Bool
    @discardableResult func forwardOrCrossArc(_ s: Int, _ arc: PDArc) -> Bool
    func finishState(_ s: Int, _ parent: Int?, _ arc: PDArc?)
    func finishVisit()
}

// OpenFst 1.5.3 dfs-visit.h DfsVisit (AnyArcFilter), iterative form.
// nstates is captured once: color may grow past it via arc targets, but
// the outer root bound stays the state count (as in OpenFst).
func pdDfsVisit(_ fst: PDFst, _ visitor: PDfsVisitor) {
    visitor.initVisit(fst)
    guard let start = fst.start else {
        visitor.finishVisit()
        return
    }
    let nstates = fst.states.count
    var color = [Int](repeating: 0, count: nstates)
    var root = start
    var dfs = true
    while dfs && root < nstates {
        color[root] = 1
        var stack = [(state: root, arcIndex: 0)]
        dfs = visitor.initState(root, root)
        while !stack.isEmpty {
            let entry = stack[stack.count - 1]
            let s = entry.state
            if s >= color.count {
                color.append(
                    contentsOf: [Int](
                        repeating: 0, count: s + 1 - color.count))
            }
            let arcs = fst.states[s].arcs
            if !dfs || entry.arcIndex >= arcs.count {
                color[s] = 2
                stack.removeLast()
                if let parent = stack.last {
                    let parentArcs = fst.states[parent.state].arcs
                    visitor.finishState(
                        s, parent.state,
                        parentArcs.isEmpty ? nil
                            : parentArcs[parent.arcIndex])
                    stack[stack.count - 1].arcIndex += 1
                } else {
                    visitor.finishState(s, nil, nil)
                }
                continue
            }
            let arc = arcs[entry.arcIndex]
            if arc.nextstate >= color.count {
                color.append(
                    contentsOf: [Int](
                        repeating: 0, count: arc.nextstate + 1 - color.count))
            }
            let next = arc.nextstate
            let nextColor = color[next]
            if nextColor == 0 {
                dfs = visitor.treeArc(s, arc)
                if !dfs {
                    continue
                }
                color[next] = 1
                stack.append((state: next, arcIndex: 0))
                dfs = visitor.initState(next, root)
            } else if nextColor == 1 {
                dfs = visitor.backArc(s, arc)
                stack[stack.count - 1].arcIndex += 1
            } else {
                dfs = visitor.forwardOrCrossArc(s, arc)
                stack[stack.count - 1].arcIndex += 1
            }
        }
        if root == start {
            root = 0
        } else {
            root += 1
        }
        while root < color.count && color[root] != 0 {
            root += 1
        }
    }
    visitor.finishVisit()
}

final class PDTopOrderVisitor: PDfsVisitor {
    var order: [Int]? = nil
    var acyclic: Bool? = nil
    private var finish: [Int] = []

    func initVisit(_ fst: PDFst) {
        finish = []
        acyclic = true
    }

    func initState(_ s: Int, _ root: Int) -> Bool { true }

    func treeArc(_ s: Int, _ arc: PDArc) -> Bool { true }

    func backArc(_ s: Int, _ arc: PDArc) -> Bool {
        acyclic = false
        return false
    }

    func forwardOrCrossArc(_ s: Int, _ arc: PDArc) -> Bool { true }

    func finishState(_ s: Int, _ parent: Int?, _ arc: PDArc?) {
        finish.append(s)
    }

    func finishVisit() {
        guard acyclic == true else { return }
        let n = finish.count
        var result = [Int](repeating: -1, count: n)
        for index in 0..<n {
            result[finish[n - 1 - index]] = index
        }
        order = result
    }
}

// OpenFst 1.5.3 statesort.h StateSort: order[i] = new id of old state i.
func pdStateSort(_ fst: PDFst, order: [Int]) {
    precondition(order.count == fst.states.count, "StateSort: bad order")
    guard fst.start != nil else { return }
    let props = fst.props & PDProps.kStateSortProperties
    var newId = [Int](repeating: 0, count: order.count)
    for (old, new) in order.enumerated() {
        newId[old] = new
    }
    var newStates = [PDFst.State?](repeating: nil, count: order.count)
    for (old, new) in order.enumerated() {
        newStates[new] = fst.states[old]
    }
    var states: [PDFst.State] = []
    states.reserveCapacity(order.count)
    for entry in newStates {
        guard let state = entry else {
            fatalError("StateSort: bad order permutation")
        }
        states.append(state)
    }
    for index in states.indices {
        for arcIndex in states[index].arcs.indices {
            states[index].arcs[arcIndex].nextstate =
                newId[states[index].arcs[arcIndex].nextstate]
        }
    }
    fst.states = states
    fst.start = newId[fst.start!]
    fst.props = props
}

func pdTopSort(_ fst: PDFst) -> Bool {
    let visitor = PDTopOrderVisitor()
    pdDfsVisit(fst, visitor)
    if visitor.acyclic == true, let order = visitor.order {
        pdStateSort(fst, order: order)
        fst.props |= (PDProps.kAcyclic | PDProps.kInitialAcyclic
            | PDProps.kTopSorted)
    } else {
        fst.props |= (PDProps.kCyclic | PDProps.kNotTopSorted)
    }
    return visitor.acyclic == true
}

// OpenFst 1.5.3 connect.h SccVisitor (access/coaccess only).
final class PDSccVisitor: PDfsVisitor {
    var access: [Bool] = []
    var coaccess: [Bool] = []
    private var dfnumber: [Int] = []
    private var lowlink: [Int] = []
    private var onstack: [Bool] = []
    private var stack: [Int] = []
    private var nstates = 0
    private var start = 0
    private weak var fst: PDFst?

    func initVisit(_ fst: PDFst) {
        self.fst = fst
        start = fst.start ?? 0
        access = []
        coaccess = []
        dfnumber = []
        lowlink = []
        onstack = []
        stack = []
        nstates = 0
    }

    func initState(_ s: Int, _ root: Int) -> Bool {
        stack.append(s)
        while dfnumber.count <= s {
            access.append(false)
            coaccess.append(false)
            dfnumber.append(-1)
            lowlink.append(-1)
            onstack.append(false)
        }
        dfnumber[s] = nstates
        lowlink[s] = nstates
        onstack[s] = true
        access[s] = root == start
        nstates += 1
        return true
    }

    func treeArc(_ s: Int, _ arc: PDArc) -> Bool { true }

    func backArc(_ s: Int, _ arc: PDArc) -> Bool {
        let t = arc.nextstate
        if dfnumber[t] < lowlink[s] {
            lowlink[s] = dfnumber[t]
        }
        if coaccess[t] {
            coaccess[s] = true
        }
        return true
    }

    func forwardOrCrossArc(_ s: Int, _ arc: PDArc) -> Bool {
        let t = arc.nextstate
        if dfnumber[t] < dfnumber[s] && onstack[t] {
            if dfnumber[t] < lowlink[s] {
                lowlink[s] = dfnumber[t]
            }
        }
        if coaccess[t] {
            coaccess[s] = true
        }
        return true
    }

    func finishState(_ s: Int, _ parent: Int?, _ arc: PDArc?) {
        guard let fst else { return }
        if fst.final(s) != fst.zeroW {
            coaccess[s] = true
        }
        if dfnumber[s] == lowlink[s] {
            var index = stack.count
            var sccCoaccess = false
            while true {
                index -= 1
                let t = stack[index]
                if coaccess[t] {
                    sccCoaccess = true
                }
                if s == t {
                    break
                }
            }
            while true {
                let t = stack.removeLast()
                if sccCoaccess {
                    coaccess[t] = true
                }
                onstack[t] = false
                if s == t {
                    break
                }
            }
        }
        if let parent {
            if coaccess[s] {
                coaccess[parent] = true
            }
            if lowlink[s] < lowlink[parent] {
                lowlink[parent] = lowlink[s]
            }
        }
    }

    func finishVisit() {}
}

func pdConnect(_ fst: PDFst) {
    let visitor = PDSccVisitor()
    pdDfsVisit(fst, visitor)
    var keep: [Int] = []
    for s in 0..<fst.states.count {
        if s < visitor.access.count, visitor.access[s], visitor.coaccess[s] {
            keep.append(s)
        }
    }
    fst.deleteStates(keep: keep)
    fst.props |= (PDProps.kAccessible | PDProps.kCoAccessible)
}

// ArcMap(fst, InvertMapper): swaps labels, recomputes properties via
// InvertProperties with the full kFstProperties mask.
func pdInvert(_ fst: PDFst) {
    for index in fst.states.indices {
        for arcIndex in fst.states[index].arcs.indices {
            let arc = fst.states[index].arcs[arcIndex]
            fst.states[index].arcs[arcIndex].ilabel = arc.olabel
            fst.states[index].arcs[arcIndex].olabel = arc.ilabel
        }
    }
    fst.props = pdInvertProperties(fst.props)
}

// ArcSort(fst, ILabelCompare).  libc++ std::sort is unstable but the raw
// lattice's per-state arc counts are small enough that it degrades to
// insertion sort (stable); a stable sort is equivalent.
func pdArcSortIlabel(_ fst: PDFst) {
    for index in fst.states.indices {
        fst.states[index].arcs = pdStableSorted(
            fst.states[index].arcs
        ) { $0.ilabel < $1.ilabel }
    }
    var props = (fst.props & PDProps.kArcSortProperties)
        | PDProps.kILabelSorted
    if fst.props & PDProps.kAcceptor != 0 {
        props |= PDProps.kOLabelSorted
    }
    fst.props = props
}

// MARK: - Task heap (libc++ priority_queue, hole-based sift up/down)

final class PDTask {
    let state: Int
    let label: Int
    var subset: [PDElem] = []
    var priorityCost: Double = .infinity

    init(state: Int, label: Int) {
        self.state = state
        self.label = label
    }
}

// std::priority_queue<Task*, vector, TaskCompare> where comp(a, b) is
// a.priority_cost > b.priority_cost ("a is worse than b").  pop uses the
// LLVM 17+ Floyd variant linked into the EAR binary (0x32b560 calls
// __floyd_sift_down + __sift_up): the top is saved, the hole descends to
// a leaf by promoting the better child at each level, the old last
// element fills the hole and sifts up over the prefix above it.
struct PDTaskHeap {
    private(set) var items: [PDTask] = []

    var count: Int { items.count }
    var isEmpty: Bool { items.isEmpty }
    var top: PDTask { items[0] }

    private func isWorse(_ a: PDTask, _ b: PDTask) -> Bool {
        a.priorityCost > b.priorityCost
    }

    mutating func push(_ task: PDTask) {
        items.append(task)
        siftUpRange(items.count)
    }

    // libc++ __sift_up(first, first + length, comp, length): sifts the
    // element at index length - 1 up within the prefix [0, length).
    private mutating func siftUpRange(_ length: Int) {
        guard length > 1 else { return }
        var level = (length - 2) / 2
        var ptr = level
        var last = length - 1
        if isWorse(items[ptr], items[last]) {
            let value = items[last]
            while true {
                items[last] = items[ptr]
                last = ptr
                if level == 0 {
                    break
                }
                level = (level - 1) / 2
                ptr = level
                if !isWorse(items[ptr], value) {
                    break
                }
            }
            items[last] = value
        }
    }

    // Modern libc++ __pop_heap (Floyd variant): the Python prototype's
    // pop(), which reproduced the runtime's wave-1 task order bit-exactly.
    mutating func pop() -> PDTask {
        let removed = items[0]
        let n = items.count
        if n > 1 {
            var hole = 0
            var child = 0
            while true {
                child = 2 * child + 1
                if (child + 1) < n, isWorse(items[child], items[child + 1]) {
                    child += 1
                }
                items[hole] = items[child]
                hole = child
                if child > (n - 2) / 2 {
                    break
                }
            }
            let last = n - 1
            if hole == last {
                items[hole] = removed
            } else {
                items[hole] = items[last]
                hole += 1
                items[last] = removed
                siftUpRange(hole)
            }
        }
        items.removeLast()
        return removed
    }
}

// MARK: - LatticeDeterminizerPruned (kaldi 5.4 + EAR fork)

struct PDElem: Equatable {
    let state: Int
    let string: [Int]
    let weight: PDWeight
}

struct PDElemKey: Hashable {
    let state: Int
    let string: [Int]
}

typealias PDSig = [PDElemKey]

struct PDTempArc {
    let ilabel: Int
    let string: [Int]
    let nextstate: Int?
    let weight: PDWeight
}

final class PDOutputStateRec {
    let minimalSubset: [PDElem]
    var arcs: [PDTempArc] = []
    let forwardCost: Double

    init(minimalSubset: [PDElem], forwardCost: Double) {
        self.minimalSubset = minimalSubset
        self.forwardCost = forwardCost
    }
}

func pdSig(_ subset: [PDElem]) -> PDSig {
    subset.map { PDElemKey(state: $0.state, string: $0.string) }
}

func pdSubsetsEqual(_ a: [PDElem], _ b: [PDElem], delta: Float) -> Bool {
    guard a.count == b.count else { return false }
    for (e1, e2) in zip(a, b) {
        if e1.state != e2.state || e1.string != e2.string {
            return false
        }
        if !pdApproxEqual(e1.weight, e2.weight, delta: delta) {
            return false
        }
    }
    return true
}

final class PDDeterminizer {
    let ifst: PDFst
    let beam: Double
    let delta: Float
    var outputStates: [PDOutputStateRec] = []
    // fork semantics: the minimal-hash lookup only feeds the warning —
    // every path falls through to state creation (§3.11 fork change 2).
    var minimalHash: [PDSig: [(subset: [PDElem], stateId: Int)]] = [:]
    var initialHash: [PDSig: [(subsetIn: [PDElem],
                                stateId: Int,
                                weight: PDWeight,
                                common: [Int])]] = [:]
    var queue = PDTaskHeap()
    var backward: [Double] = []
    var cutoff: Double? = nil
    var isymbolOrFinal: [Int: Bool] = [:]

    init(ifst: PDFst, beam: Double, delta: Float) {
        self.ifst = ifst
        self.beam = beam
        self.delta = delta
    }

    private func isIsymbolOrFinal(_ state: Int) -> Bool {
        if let cached = isymbolOrFinal[state] {
            return cached
        }
        var result = false
        if !pdIsZero(ifst.final(state)) {
            result = true
        } else {
            for arc in ifst.states[state].arcs
            where arc.ilabel != 0 && !pdIsZero(arc.weight) {
                result = true
                break
            }
        }
        isymbolOrFinal[state] = result
        return result
    }

    private func convertToMinimal(_ subset: inout [PDElem]) {
        subset = subset.filter { isIsymbolOrFinal($0.state) }
    }

    private func computeBackwardWeight() {
        backward = [Double](repeating: 0, count: ifst.states.count)
        for s in stride(from: ifst.states.count - 1, through: 0, by: -1) {
            var cost = pdToCost(ifst.final(s))
            for arc in ifst.states[s].arcs {
                let candidate = pdToCost(arc.weight) + backward[arc.nextstate]
                if candidate < cost {
                    cost = candidate
                }
            }
            backward[s] = cost
        }
        guard let start = ifst.start else { return }
        let best = backward[start]
        if best == .infinity {
            fputs("phone_det: warning: total weight is zero\n", stderr)
        }
        cutoff = best + beam
    }

    // fork semantics (§3.11 fork change 1): no std::sort after the walk —
    // the cur_subset unordered_map is copied in libc++ iteration order =
    // REVERSE of first-insertion order (re-assignment does not move an
    // entry).
    private func epsilonClosure(_ subset: inout [PDElem]) {
        var cur: [Int: PDElem] = [:]
        var insertion: [Int] = []
        insertion.reserveCapacity(subset.count)
        var heap: [(state: Int, serial: Int, elem: PDElem)] = []
        var serial = 0
        let sortedArcs = ifst.props & PDProps.kILabelSorted != 0
        var replaced = false
        for elem in subset {
            heapAppend(&heap, (elem.state, serial, elem))
            serial += 1
            cur[elem.state] = elem
            insertion.append(elem.state)
        }
        while let entry = heapPop(&heap) {
            let elem = entry.elem
            if replaced, cur[elem.state] != elem {
                continue
            }
            let arcs = ifst.states[elem.state].arcs
            for arc in arcs {
                if sortedArcs, arc.ilabel != 0 {
                    break
                }
                if arc.ilabel != 0 || pdIsZero(arc.weight) {
                    continue
                }
                let nextState = arc.nextstate
                let nextWeight = pdTimes(elem.weight, arc.weight)
                var string = elem.string
                if arc.olabel != 0 {
                    string.append(arc.olabel)
                }
                if let existing = cur[nextState] {
                    var comp = pdCompare(nextWeight, existing.weight)
                    if comp == 0 {
                        comp = pdWeightStringCompare(
                            nextWeight, string, existing.weight,
                            existing.string)
                    }
                    if comp == 1 {
                        let newElem = PDElem(
                            state: nextState, string: string,
                            weight: nextWeight)
                        cur[nextState] = newElem
                        heapAppend(&heap, (nextState, serial, newElem))
                        serial += 1
                        replaced = true
                    }
                } else {
                    let newElem = PDElem(
                        state: nextState, string: string,
                        weight: nextWeight)
                    cur[nextState] = newElem
                    insertion.append(nextState)
                    heapAppend(&heap, (nextState, serial, newElem))
                    serial += 1
                }
            }
        }
        subset = insertion.reversed().map { cur[$0]! }
    }

    // Returns (totWeight, commonString); mutates subset in place.
    private func normalizeSubset(
        _ subset: inout [PDElem]
    ) -> (PDWeight, [Int]) {
        guard let first = subset.first else {
            fputs("phone_det: warning: empty subset\n", stderr)
            return (PDWeight.latticeZero(), [])
        }
        var common = first.string
        var weight = first.weight
        for elem in subset.dropFirst() {
            weight = pdPlus(weight, elem.weight)
            var len = 0
            while len < common.count, len < elem.string.count,
                  common[len] == elem.string[len] {
                len += 1
            }
            if len != common.count {
                common.removeSubrange(len...)
            }
        }
        let prefixLen = common.count
        var out: [PDElem] = []
        out.reserveCapacity(subset.count)
        for elem in subset {
            let remainder = elem.string.count > prefixLen
                ? Array(elem.string[prefixLen...]) : []
            out.append(PDElem(
                state: elem.state,
                string: remainder,
                weight: pdDivide(elem.weight, weight)
            ))
        }
        subset = out
        return (weight, common)
    }

    // Elements arrive sorted on state; merge equal states keeping the
    // better (weight, string) by the internal Compare.
    private func makeSubsetUnique(_ subset: inout [PDElem]) {
        var out: [PDElem] = []
        out.reserveCapacity(subset.count)
        for elem in subset {
            if let last = out.last, last.state == elem.state {
                if pdWeightStringCompare(
                    elem.weight, elem.string, last.weight, last.string) == 1 {
                    out[out.count - 1] = elem
                }
            } else {
                out.append(elem)
            }
        }
        subset = out
    }

    private func minimalToStateId(
        _ subset: [PDElem], forwardCost: Double
    ) -> Int {
        let sig = pdSig(subset)
        for candidate in minimalHash[sig] ?? [] {
            if pdSubsetsEqual(candidate.subset, subset, delta: delta) {
                if forwardCost
                    < outputStates[candidate.stateId].forwardCost - 0.1 {
                    fputs(
                        "phone_det: warn: new cost \(forwardCost) < stored "
                            + "\(outputStates[candidate.stateId].forwardCost)\n",
                        stderr)
                }
                break
            }
        }
        let stateId = outputStates.count
        let record = PDOutputStateRec(
            minimalSubset: subset, forwardCost: forwardCost)
        minimalHash[sig, default: []].append((subset, stateId))
        outputStates.append(record)
        processFinal(stateId)
        processTransitions(stateId)
        return stateId
    }

    private func initialToStateId(
        _ subsetIn: [PDElem], forwardCost: Double
    ) -> (stateId: Int, weight: PDWeight, common: [Int]) {
        let sig = pdSig(subsetIn)
        for candidate in initialHash[sig] ?? [] {
            if pdSubsetsEqual(candidate.subsetIn, subsetIn, delta: delta) {
                return (candidate.stateId, candidate.weight, candidate.common)
            }
        }
        var subset = subsetIn
        epsilonClosure(&subset)
        convertToMinimal(&subset)
        let (weight, common) = normalizeSubset(&subset)
        let stateId = minimalToStateId(
            subset, forwardCost: forwardCost + pdToCost(weight))
        initialHash[sig, default: []].append(
            (subsetIn, stateId, weight, common))
        return (stateId, weight, common)
    }

    private func processFinal(_ ostateId: Int) {
        let state = outputStates[ostateId]
        var finalWeight: PDWeight? = nil
        var finalString: [Int] = []
        var isFinal = false
        for elem in state.minimalSubset {
            let thisWeight = pdTimes(elem.weight, ifst.final(elem.state))
            let thisString = elem.string
            if !pdIsZero(thisWeight), !isFinal
                || pdWeightStringCompare(
                    thisWeight, thisString,
                    finalWeight ?? PDWeight.latticeZero(), finalString) == 1 {
                isFinal = true
                finalWeight = thisWeight
                finalString = thisString
            }
        }
        if isFinal, let weight = finalWeight,
           pdToCost(weight) + state.forwardCost <= (cutoff ?? -.infinity) {
            state.arcs.append(PDTempArc(
                ilabel: 0, string: finalString, nextstate: nil,
                weight: weight))
        }
    }

    private func processTransitions(_ ostateId: Int) {
        let state = outputStates[ostateId]
        // (ilabel, elem); sorted stably on (ilabel, state) — the merged
        // result after MakeSubsetUnique is order-independent for equal
        // keys, so a stable sort matches the runtime.
        var allElems: [(Int, PDElem)] = []
        for elem in state.minimalSubset {
            for arc in ifst.states[elem.state].arcs {
                if arc.ilabel == 0 || pdIsZero(arc.weight) {
                    continue
                }
                var string = elem.string
                if arc.olabel != 0 {
                    string.append(arc.olabel)
                }
                allElems.append((arc.ilabel, PDElem(
                    state: arc.nextstate,
                    string: string,
                    weight: pdTimes(elem.weight, arc.weight))))
            }
        }
        allElems = pdStableSorted(allElems) {
            if $0.0 != $1.0 { return $0.0 < $1.0 }
            return $0.1.state < $1.1.state
        }
        var index = 0
        while index < allElems.count {
            let ilabel = allElems[index].0
            let task = PDTask(state: ostateId, label: ilabel)
            while index < allElems.count, allElems[index].0 == ilabel {
                let elem = allElems[index].1
                task.subset.append(elem)
                task.priorityCost = min(
                    task.priorityCost,
                    pdToCost(elem.weight) + backward[elem.state])
                index += 1
            }
            task.priorityCost += state.forwardCost
            if task.priorityCost > (cutoff ?? .infinity) {
                continue
            }
            var subset = task.subset
            makeSubsetUnique(&subset)
            task.subset = subset
            queue.push(task)
        }
    }

    private func processTransition(
        _ ostateId: Int, ilabel: Int, subset: inout [PDElem]
    ) {
        let forwardCost = outputStates[ostateId].forwardCost
        let (totWeight, commonStr) = normalizeSubset(&subset)
        let next = initialToStateId(
            subset, forwardCost: forwardCost + pdToCost(totWeight))
        let fullString = commonStr + next.common
        let weight = pdTimes(totWeight, next.weight)
        outputStates[ostateId].arcs.append(PDTempArc(
            ilabel: ilabel, string: fullString, nextstate: next.stateId,
            weight: weight))
    }

    private func initializeDeterminization() {
        computeBackwardWeight()
        guard let start = ifst.start else { return }
        var subset = [PDElem(
            state: start, string: [], weight: PDWeight.latticeOne())]
        epsilonClosure(&subset)
        convertToMinimal(&subset)
        let record = PDOutputStateRec(minimalSubset: subset, forwardCost: 0)
        let sig = pdSig(subset)
        minimalHash[sig, default: []].append((subset, 0))
        outputStates.append(record)
        processFinal(0)
        processTransitions(0)
    }

    @discardableResult
    func determinize() -> Double {
        initializeDeterminization()
        while !queue.isEmpty {
            let task = queue.pop()
            var subset = task.subset
            processTransition(task.state, ilabel: task.label, subset: &subset)
        }
        // The prototype drains the queue, so the effective beam is the
        // configured beam; the runtime's multi-wave retry (§3.11 arc-level
        // residual) is not part of the validated path content.
        return beam
    }

    // Output(MutableFst<Arc>*): strings become chained olabel arcs.
    func outputArcs(_ ofst: PDFst) {
        ofst.deleteAllStates()
        if outputStates.isEmpty {
            ofst.start = nil
            return
        }
        for _ in outputStates {
            ofst.addState()
        }
        ofst.setStart(0)
        for (stateId, state) in outputStates.enumerated() {
            for tempArc in state.arcs {
                let seq = tempArc.string
                if tempArc.nextstate == nil {
                    var cur = stateId
                    for (i, label) in seq.enumerated() {
                        ofst.addState()
                        let nextState = ofst.states.count - 1
                        let weight = i == 0
                            ? tempArc.weight : PDWeight.latticeOne()
                        ofst.addArc(cur, PDArc(
                            ilabel: 0, olabel: label,
                            weight: weight, nextstate: nextState))
                        cur = nextState
                    }
                    ofst.setFinal(
                        cur,
                        seq.isEmpty
                            ? tempArc.weight : PDWeight.latticeOne())
                } else {
                    var cur = stateId
                    for i in 0..<max(0, seq.count - 1) {
                        ofst.addState()
                        let nextState = ofst.states.count - 1
                        let weight = i == 0
                            ? tempArc.weight : PDWeight.latticeOne()
                        let ilabel = i == 0 ? tempArc.ilabel : 0
                        ofst.addArc(cur, PDArc(
                            ilabel: ilabel, olabel: seq[i],
                            weight: weight, nextstate: nextState))
                        cur = nextState
                    }
                    let weight = seq.count <= 1
                        ? tempArc.weight : PDWeight.latticeOne()
                    let ilabel = seq.count <= 1 ? tempArc.ilabel : 0
                    let olabel = seq.last ?? 0
                    ofst.addArc(cur, PDArc(
                        ilabel: ilabel, olabel: olabel,
                        weight: weight, nextstate: tempArc.nextstate!))
                }
            }
        }
    }

    // Output(MutableFst<CompactArc>*): acceptor arcs (ilabel == olabel)
    // with the string folded into the weight.
    func outputCompact(_ ofst: PDFst) {
        ofst.deleteAllStates()
        if outputStates.isEmpty {
            ofst.start = nil
            return
        }
        for _ in outputStates {
            ofst.addState()
        }
        ofst.setStart(0)
        for (stateId, state) in outputStates.enumerated() {
            for tempArc in state.arcs {
                let weight = PDWeight(
                    v1: tempArc.weight.v1, v2: tempArc.weight.v2,
                    string: tempArc.string)
                if tempArc.nextstate == nil {
                    ofst.setFinal(stateId, weight)
                } else {
                    ofst.addArc(stateId, PDArc(
                        ilabel: tempArc.ilabel,
                        olabel: tempArc.ilabel,
                        weight: weight,
                        nextstate: tempArc.nextstate!))
                }
            }
        }
    }
}

// MARK: - Closure-worklist min-heap on (state, serial)

// heapq with (state, serial, elem) keys: serials are unique, so popping
// the minimum tuple is exactly ascending (state, serial) order.
private func heapAppend(
    _ heap: inout [(state: Int, serial: Int, elem: PDElem)],
    _ entry: (state: Int, serial: Int, elem: PDElem)
) {
    heap.append(entry)
    var index = heap.count - 1
    while index > 0 {
        let parent = (index - 1) / 2
        if heapEntryLess(heap[index], heap[parent]) {
            heap.swapAt(index, parent)
            index = parent
        } else {
            break
        }
    }
}

private func heapEntryLess(
    _ a: (state: Int, serial: Int, elem: PDElem),
    _ b: (state: Int, serial: Int, elem: PDElem)
) -> Bool {
    if a.state != b.state { return a.state < b.state }
    return a.serial < b.serial
}

private func heapPop(
    _ heap: inout [(state: Int, serial: Int, elem: PDElem)]
) -> (state: Int, serial: Int, elem: PDElem)? {
    guard let top = heap.first else { return nil }
    heap[0] = heap[heap.count - 1]
    heap.removeLast()
    var index = 0
    while true {
        let left = 2 * index + 1
        let right = left + 1
        var smallest = index
        if left < heap.count, heapEntryLess(heap[left], heap[smallest]) {
            smallest = left
        }
        if right < heap.count, heapEntryLess(heap[right], heap[smallest]) {
            smallest = right
        }
        if smallest == index {
            break
        }
        heap.swapAt(index, smallest)
        index = smallest
    }
    return top
}

// MARK: - InsertPhones / DeletePhones / CreateSuperFinal

// First-pass transition model (final.mdl): 16285 one-state phones, tid
// 2(p-1)+1 = self-loop, 2(p-1)+2 = exit; TransitionIdToHmmState(tid) == 0
// always, so the insert predicate reduces to "exit tid" (even tids).
func pdTidToPhone(_ tid: Int) -> Int {
    (tid + 1) / 2
}

func pdTidIsSelfLoop(_ tid: Int) -> Bool {
    tid % 2 == 1
}

private func pdHighestNumberedInputSymbol(_ fst: PDFst) -> Int {
    var highest = 0
    for state in fst.states {
        for arc in state.arcs where arc.ilabel > highest {
            highest = arc.ilabel
        }
    }
    return highest
}

@discardableResult
func pdInsertPhones(_ fst: PDFst) -> Int {
    let firstPhoneLabel = pdHighestNumberedInputSymbol(fst) + 1
    var state = 0
    while state < fst.states.count {
        if state != fst.start {
            // `arcs` is a live alias in the prototype; new states appended
            // by addState never extend THIS state's arc list, so a local
            // copy stays in sync while set_value writes back.
            let arcs = fst.states[state].arcs
            var index = 0
            while index < arcs.count {
                var arc = arcs[index]
                if arc.olabel != 0, !pdTidIsSelfLoop(arc.olabel) {
                    let phone = pdTidToPhone(arc.olabel)
                    if arc.ilabel == 0 {
                        arc.ilabel = firstPhoneLabel + phone
                    } else {
                        fst.addState()
                        let additional = fst.states.count - 1
                        let nextState = arc.nextstate
                        arc.nextstate = additional
                        fst.addArc(additional, PDArc(
                            ilabel: firstPhoneLabel + phone, olabel: 0,
                            weight: PDWeight.latticeOne(),
                            nextstate: nextState))
                    }
                }
                fst.setValue(state, index, arc)
                index += 1
            }
        }
        state += 1
    }
    return firstPhoneLabel
}

func pdDeletePhones(_ fst: PDFst, firstPhoneLabel: Int) {
    for state in 0..<fst.states.count {
        let count = fst.states[state].arcs.count
        for index in 0..<count {
            var arc = fst.states[state].arcs[index]
            if arc.ilabel >= firstPhoneLabel {
                arc.ilabel = 0
            }
            fst.setValue(state, index, arc)
        }
    }
}

@discardableResult
func pdCreateSuperFinal(_ fst: PDFst) -> Int {
    // NOT called by the runtime pipeline (see runPhoneDetPipeline): kept
    // for reference experiments only.  Stock kaldi semantics — single
    // final + One weight + no out-arcs → no-op.
    let numStates = fst.states.count
    var finalStates: [Int] = []
    for s in 0..<numStates where fst.final(s) != fst.zeroW {
        finalStates.append(s)
    }
    if finalStates.count == 1 {
        if fst.final(finalStates[0]) == fst.oneW {
            if fst.states[finalStates[0]].arcs.isEmpty {
                return finalStates[0]
            }
        }
    }
    let finalState = fst.addState()
    fst.setFinal(finalState, fst.oneW)
    for s in finalStates {
        let weight = fst.final(s)
        fst.setFinal(s, fst.zeroW)
        fst.addArc(s, PDArc(
            ilabel: 0, olabel: 0, weight: weight, nextstate: finalState))
    }
    return finalState
}

// MARK: - Wrapper pipeline (DeterminizeLatticePhonePrunedWrapper)

private func pdKnownTopsorted(_ fst: PDFst) -> Bool {
    if fst.props & PDProps.kTopSorted != 0 {
        return true
    }
    if fst.props & PDProps.kNotTopSorted != 0 {
        return false
    }
    for (s, state) in fst.states.enumerated() {
        for arc in state.arcs where arc.nextstate <= s {
            fst.props |= PDProps.kNotTopSorted
            return false
        }
    }
    fst.props |= PDProps.kTopSorted
    return true
}

private func pdDeterminizeLatticePruned(
    _ ifst: PDFst, beam: Double, delta: Float, compact: Bool
) -> PDFst {
    let determinizer = PDDeterminizer(ifst: ifst, beam: beam, delta: delta)
    determinizer.determinize()
    if compact {
        let ofst = PDFst(
            weightMarks: (PDWeight.compactZero(), PDWeight.compactOne()))
        determinizer.outputCompact(ofst)
        return ofst
    }
    determinizer.outputArcs(ifst)
    return ifst
}

// fst::DeterminizeLatticePhonePrunedWrapper semantics (5.4): the caller
// has already run Connect(raw).
func pdDeterminizeWordLattice(_ raw: PDFst, beam: Double, delta: Float)
    -> PDFst {
    let fst = raw
    pdInvert(fst)
    if !pdKnownTopsorted(fst) {
        if !pdTopSort(fst) {
            fputs("phone_det: TopSort of raw lattice failed\n", stderr)
        }
    }
    pdArcSortIlabel(fst)

    let firstPhoneLabel = pdInsertPhones(fst)
    if !pdTopSort(fst) {
        fputs("phone_det: TopSort after InsertPhones failed\n", stderr)
    }
    _ = pdDeterminizeLatticePruned(fst, beam: beam, delta: delta, compact: false)
    pdDeletePhones(fst, firstPhoneLabel: firstPhoneLabel)
    if !pdTopSort(fst) {
        fputs("phone_det: TopSort after DeletePhones failed\n", stderr)
    }

    let compact = pdDeterminizeLatticePruned(
        fst, beam: beam, delta: delta, compact: true)
    pdConnect(compact)
    return compact
}

func pdScaleW2(_ fst: PDFst, factor: Float) {
    for index in fst.states.indices {
        for arcIndex in fst.states[index].arcs.indices {
            let arc = fst.states[index].arcs[arcIndex]
            fst.states[index].arcs[arcIndex].weight = PDWeight(
                v1: arc.weight.v1,
                v2: arc.weight.v2 * factor,
                string: arc.weight.string)
        }
        if let final = fst.states[index].final {
            fst.states[index].final = PDWeight(
                v1: final.v1,
                v2: final.v2 * factor,
                string: final.string)
        }
    }
}

// doEverythingWithRawLattice tail (binary-validated, 2026-11-22): the
// CreateSuperFinal + TopSortCompactLatticeIfNeeded block at
// 0x3dc604-0x3dc700 is gated by [decoder+0x299] == 1, and that flag is
// HARD-ZEROED — the only write in the whole binary is the constructor's
// `strb wzr` (0x1cbaa0); both readers (0x3dc5f8 in
// doEverythingWithRawLattice, 0x27201c in OnlineLmRescoringDecoder::
// runImpl) branch away on != 1.  The runtime therefore NEVER applies a
// superfinal here (captures: 0011 keeps 9 finals/31 states, 0023 keeps
// 4 finals/9 states, no eps arcs).  The word lattice = wrapper output
// (naturally forward-arc/topsorted) + the property-gated TopSort.
func runPhoneDetPipeline(
    raw: PDFst, beam: Double, delta: Float = pdDelta, w2Scale: Float?,
    superfinal: Bool = false
) -> PDFst {
    pdConnect(raw)
    let compact = pdDeterminizeWordLattice(raw, beam: beam, delta: delta)
    if !pdKnownTopsorted(compact) {
        _ = pdTopSort(compact)
    }
    if superfinal {
        // Reference only (kaldi-stock tail); NOT what the runtime does.
        pdCreateSuperFinal(compact)
        if compact.props & PDProps.kTopSorted == 0 {
            if !pdTopSort(compact) {
                fputs("phone_det: TopSortCompactLattice failed\n", stderr)
            }
        }
    }
    if let w2Scale {
        pdScaleW2(compact, factor: w2Scale)
    }
    return compact
}

// MARK: - Compact-lattice path enumeration

struct PDCompactPath {
    // Word symbols along the path (compact-lattice arc labels).
    let words: [Int]
    let w1: Float
    let w2: Float
    let tids: [Int]
}

func pdCompactPaths(_ fst: PDFst) -> [PDCompactPath] {
    var out: [PDCompactPath] = []
    func dfs(_ state: Int, _ words: [Int], _ w1: Float, _ w2: Float,
             _ tids: [Int]) {
        if let final = fst.states[state].final {
            out.append(PDCompactPath(
                words: words,
                w1: w1 + final.v1,
                w2: w2 + final.v2,
                tids: tids + (final.string ?? [])))
        }
        for arc in fst.states[state].arcs {
            var nextWords = words
            if arc.olabel != 0 {
                nextWords.append(arc.olabel)
            }
            dfs(
                arc.nextstate,
                nextWords,
                w1 + arc.weight.v1,
                w2 + arc.weight.v2,
                tids + (arc.weight.string ?? []))
        }
    }
    if let start = fst.start {
        dfs(start, [], 0, 0, [])
    }
    return out
}

// MARK: - Capture IO (tools/phone_det.py --dump format)

// CUTOFF_RAWLAT capture -> PDFst (LatticeWeight, tid ilabels).  The
// capture stores Infinity/NaN tokens (python json), which
// JSONSerialization rejects; they are rewritten to 1e308 and re-detected
// by magnitude.  Non-rawlat lines (cutoff events etc.) carry NaN too and
// must survive parsing before the event filter.
enum PDPhoneDetError: Error {
    case noRawLatEvent(String)
    case badCapture(String)
}

func pdLoadRawLatCapture(path: URL) throws -> PDFst {
    let text = try String(contentsOf: path, encoding: .utf8)
    for line in text.split(separator: "\n") {
        let sanitized = line
            .replacingOccurrences(of: "-Infinity", with: "-1e308")
            .replacingOccurrences(of: "Infinity", with: "1e308")
            .replacingOccurrences(of: "NaN", with: "1e308")
        guard let data = sanitized.data(using: .utf8),
              let record = try JSONSerialization.jsonObject(
                  with: data
              ) as? [String: Any],
              record["event"] as? String == "rawlat",
              let lat = record["lat"] as? [String: Any]
        else { continue }
        guard let n = lat["n"] as? Int,
              let stateList = lat["states"] as? [Any?]
        else { throw PDPhoneDetError.badCapture(path.path) }
        let fst = PDFst()
        for _ in 0..<n {
            fst.addState()
        }
        for (state, rawEntry) in stateList.enumerated() {
            guard let entry = rawEntry as? [String: Any] else { continue }
            if let arcs = entry["arcs"] as? [[Any]] {
                for arc in arcs where arc.count >= 5 {
                    guard let ilabel = arc[0] as? Int,
                          let olabel = arc[1] as? Int,
                          let w1 = arc[2] as? Double,
                          let w2 = arc[3] as? Double,
                          let nextstate = arc[4] as? Int
                    else {
                        throw PDPhoneDetError.badCapture(path.path)
                    }
                    fst.addArc(state, PDArc(
                        ilabel: ilabel,
                        olabel: olabel,
                        weight: PDWeight.lattice(Float(w1), Float(w2)),
                        nextstate: nextstate))
                }
            }
        }
        for (state, rawEntry) in stateList.enumerated() {
            guard let entry = rawEntry as? [String: Any],
                  let final = entry["final"] as? [Double],
                  final.count >= 2,
                  final[0] < 1e307, final[1] < 1e307
            else { continue }
            fst.setFinal(state, PDWeight.lattice(
                Float(final[0]), Float(final[1])))
        }
        if let start = lat["start"] as? Int {
            fst.setStart(start)
        }
        return fst
    }
    throw PDPhoneDetError.noRawLatEvent(path.path)
}

// Same JSON shape as phone_det.py --dump: arcs are
// [ilabel, olabel, w1, w2, nextstate, strlen, ids] and finals are
// [f1, f2] (Infinity for non-final states).
func pdDumpCompactLattice(_ fst: PDFst) -> String {
    func number(_ value: Float) -> String {
        if value.isInfinite {
            return value < 0 ? "-Infinity" : "Infinity"
        }
        if value.isNaN {
            return "NaN"
        }
        return "\(value)"
    }
    var json = "{\"n\": \(fst.states.count), \"start\": "
    json += fst.start.map(String.init) ?? "null"
    json += ", \"states\": ["
    for (index, state) in fst.states.enumerated() {
        if index > 0 { json += ", " }
        json += "{\"arcs\": ["
        for (arcIndex, arc) in state.arcs.enumerated() {
            if arcIndex > 0 { json += ", " }
            let ids = arc.weight.string ?? []
            let idText = ids.map(String.init).joined(separator: ", ")
            json += "[\(arc.ilabel), \(arc.olabel), "
                + "\(number(arc.weight.v1)), \(number(arc.weight.v2)), "
                + "\(arc.nextstate), \(ids.count), [\(idText)]]"
        }
        json += "], \"final\": ["
        if let final = state.final {
            json += "\(number(final.v1)), \(number(final.v2))"
        } else {
            json += "Infinity, Infinity"
        }
        json += "]}"
    }
    json += "]}"
    return json
}

// Self-test entry (--phone-det-check): reproduce phone_det.py
// --rawlat/--dump on a captured raw lattice.  The determinize is pure
// f32 arithmetic (no BNNS), so the macOS binary is a valid oracle host.
func runPhoneDetSelfTest(input: URL, output: URL?) throws {
    let raw = try pdLoadRawLatCapture(path: input)
    let compact = runPhoneDetPipeline(
        raw: raw, beam: 5.0, w2Scale: 1.5)
    let paths = pdCompactPaths(compact)
    fputs(
        "phone_det: raw=\(input.lastPathComponent) states="
            + "\(compact.states.count) paths=\(paths.count)\n",
        stderr)
    if let output {
        try pdDumpCompactLattice(compact).write(
            to: output, atomically: true, encoding: .utf8)
        fputs("phone_det: dump=\(output.path)\n", stderr)
    }
}
