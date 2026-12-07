// First-pass (phone+word) determinization replay for the EAR fork.
//
// Reproduces the runtime's doEverythingWithRawLattice first pass over a
// captured raw lattice (GetRawLattice output, dumped by tools/phone_det.py):
//   Connect (verified no-op for these inputs) -> Invert -> TopSort ->
//   ArcSort(ilabel) -> DeterminizeLatticeInsertPhones -> TopSort ->
//   LatticeDeterminizerPruned (Arc output, in place, no-sort closure) ->
//   DeterminizeLatticeDeletePhones -> TopSort
// and dumps the resulting LatticeArc FST as text lines
//   A <state> <ilabel> <olabel> <w1> <w2> <next>
//   F <state> <w1> <w2>
//
// Fork deviations implemented (validated against the binary in NOTES 3.11):
//   - EpsilonClosure does NOT std::sort the subset by state at the end
//     (Kaldi 5.4 does); the elements come out in libc++ unordered_map
//     iteration order, i.e. REVERSE insertion order.
//   - The linked libc++ is the modern one (Floyd __pop_heap), matched
//     automatically by compiling with the local toolchain.
//
// Build:
//   xcrun --sdk macosx clang++ -std=c++17 -O2 -o /tmp/fpreplay \
//       tools/firstpass_replay.cc
// Run:
//   /tmp/fpreplay traces/rawlat-0039.txt /tmp/fpreplay-0039.txt

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef float BaseType;

struct LatticeWeight {
  BaseType value1, value2;
  LatticeWeight() : value1(0), value2(0) {}
  LatticeWeight(BaseType a, BaseType b) : value1(a), value2(b) {}
  static LatticeWeight Zero() {
    return LatticeWeight(std::numeric_limits<BaseType>::infinity(),
                         std::numeric_limits<BaseType>::infinity());
  }
  static LatticeWeight One() { return LatticeWeight(0, 0); }
  bool operator==(const LatticeWeight &o) const {
    return value1 == o.value1 && value2 == o.value2;
  }
  bool operator!=(const LatticeWeight &o) const { return !(*this == o); }
};

static int Compare(const LatticeWeight &w1, const LatticeWeight &w2) {
  BaseType f1 = w1.value1 + w1.value2, f2 = w2.value1 + w2.value2;
  if (f1 < f2) return 1;
  if (f1 > f2) return -1;
  if (w1.value1 < w2.value1) return 1;
  if (w1.value1 > w2.value1) return -1;
  return 0;
}

static LatticeWeight Plus(const LatticeWeight &a, const LatticeWeight &b) {
  return Compare(a, b) >= 0 ? a : b;
}

static LatticeWeight Times(const LatticeWeight &a, const LatticeWeight &b) {
  return LatticeWeight(a.value1 + b.value1, a.value2 + b.value2);
}

static LatticeWeight Divide(const LatticeWeight &a, const LatticeWeight &b) {
  BaseType x = a.value1 - b.value1, y = a.value2 - b.value2;
  if (x != x || y != y || x == -std::numeric_limits<BaseType>::infinity() ||
      y == -std::numeric_limits<BaseType>::infinity())
    return LatticeWeight::Zero();
  if (x == std::numeric_limits<BaseType>::infinity() ||
      y == std::numeric_limits<BaseType>::infinity())
    return LatticeWeight::Zero();
  return LatticeWeight(x, y);
}

static bool ApproxEqual(const LatticeWeight &a, const LatticeWeight &b,
                        float delta) {
  if (a.value1 == b.value1 && a.value2 == b.value2) return true;
  float d = (a.value1 + a.value2) - (b.value1 + b.value2);
  return std::fabs(d) <= delta;
}

static double ConvertToCost(const LatticeWeight &w) {
  return static_cast<double>(w.value1) + static_cast<double>(w.value2);
}

struct Arc {
  int ilabel, olabel;
  LatticeWeight weight;
  int nextstate;
  Arc() : ilabel(0), olabel(0), nextstate(0) {}
  Arc(int il, int ol, const LatticeWeight &w, int nx)
      : ilabel(il), olabel(ol), weight(w), nextstate(nx) {}
};

struct CompactWeight {
  LatticeWeight w;
  std::vector<int> seq;
  bool operator==(const CompactWeight &o) const {
    return w == o.w && seq == o.seq;
  }
};
struct CompactArc {
  int ilabel, olabel;
  CompactWeight weight;
  int nextstate;
  CompactArc() : ilabel(0), olabel(0), nextstate(0) {}
  CompactArc(int il, int ol, const CompactWeight &w, int nx)
      : ilabel(il), olabel(ol), weight(w), nextstate(nx) {}
};

struct VectorFst {
  std::vector<std::vector<Arc>> arcs;
  std::vector<LatticeWeight> finals;
  int start;
  VectorFst() : start(-1) {}
  int NumStates() const { return (int)arcs.size(); }
  void Resize(int n) {
    arcs.resize(n);
    finals.assign(n, LatticeWeight::Zero());
  }
  int AddState() {
    arcs.push_back(std::vector<Arc>());
    finals.push_back(LatticeWeight::Zero());
    return (int)arcs.size() - 1;
  }
};

// ---------------------------------------------------------------------------
// LatticeStringRepository (kaldi 5.4 fstext/determinize-lattice-inl.h)

class LatticeStringRepository {
 public:
  struct Entry {
    const Entry *parent;
    int i;
    bool operator==(const Entry &other) const {
      return (parent == other.parent && i == other.i);
    }
  };
  const Entry *EmptyString() { return NULL; }
  const Entry *Successor(const Entry *parent, int i) {
    if (i == 0 && parent == NULL) {
      fprintf(stderr, "SUCCESSOR-BUG: Successor(NULL, 0) from nowhere\n");
    }
    if (i == 0) {
      fprintf(stderr, "SUCCESSOR-BUG: Successor(parent=%p, 0) len=%zu\n",
              (void *)parent, parent ? Size(parent) : (size_t)0);
    }
    new_entry_->parent = parent;
    new_entry_->i = i;
    typename std::unordered_set<Entry *, EntryHash, EntryEqual>::iterator
        iter = set_.find(new_entry_);
    if (iter == set_.end()) {
      const Entry *ans = new_entry_;
      set_.insert(new_entry_);
      new_entry_ = new Entry();
      return ans;
    }
    return *iter;
  }
  const Entry *Concatenate(const Entry *a, const Entry *b) {
    if (a == NULL) return b;
    if (b == NULL) return a;
    std::vector<int> b_vec;
    ConvertToVector(b, &b_vec);
    const Entry *ans = a;
    for (size_t i = 0; i < b_vec.size(); i++) ans = Successor(ans, b_vec[i]);
    return ans;
  }
  void ReduceToCommonPrefix(const Entry *a, std::vector<int> *b) {
    size_t a_size = Size(a), b_size = b->size();
    while (a_size > b_size) {
      a = a->parent;
      a_size--;
    }
    if (b_size > a_size) b_size = a_size;
    typename std::vector<int>::iterator b_begin = b->begin();
    while (a_size != 0) {
      if (a->i != *(b_begin + a_size - 1)) b_size = a_size - 1;
      a = a->parent;
      a_size--;
    }
    if (b_size != b->size()) b->resize(b_size);
  }
  const Entry *RemovePrefix(const Entry *a, size_t n) {
    if (n == 0) return a;
    std::vector<int> a_vec;
    ConvertToVector(a, &a_vec);
    const Entry *ans = NULL;
    for (size_t i = n; i < a_vec.size(); i++) ans = Successor(ans, a_vec[i]);
    return ans;
  }
  size_t Size(const Entry *entry) const {
    size_t ans = 0;
    for (; entry; entry = entry->parent) ans++;
    return ans;
  }
  void ConvertToVector(const Entry *entry, std::vector<int> *out) const {
    size_t length = Size(entry);
    out->resize(length);
    if (entry != NULL) {
      size_t pos = length - 1;
      for (; entry != NULL; --pos) {
        (*out)[pos] = entry->i;
        entry = entry->parent;
      }
    }
  }
  const Entry *ConvertFromVector(const std::vector<int> &vec) {
    const Entry *e = NULL;
    for (size_t i = 0; i < vec.size(); i++) e = Successor(e, vec[i]);
    return e;
  }
  LatticeStringRepository() : new_entry_(new Entry) {}

 private:
  struct EntryHash {
    size_t operator()(const Entry *entry) const {
      size_t prime = 49297;
      size_t hash = (entry->i + reinterpret_cast<size_t>(entry->parent));
      size_t ans = 0;
      while (hash != 0) {
        ans = ans * prime + (hash % prime);
        hash /= prime;
      }
      return ans;
    }
  };
  struct EntryEqual {
    bool operator()(const Entry *a, const Entry *b) const {
      return (*a == *b);
    }
  };
  std::unordered_set<Entry *, EntryHash, EntryEqual> set_;
  Entry *new_entry_;
};

// ---------------------------------------------------------------------------
// LatticeDeterminizerPruned (kaldi 5.4 lat/determinize-lattice-pruned.cc,
// with the fork's no-sort closure).

class LatticeDeterminizerPruned {
 public:
  LatticeDeterminizerPruned(const VectorFst &ifst, double beam, float delta)
      : ifst_(ifst), beam_(beam), delta_(delta) {}

  void Output(VectorFst *ofst) {
    size_t n_states = output_states_.size();
    ofst->Resize(0);
    if (n_states == 0) {
      ofst->start = -1;
      return;
    }
    ofst->Resize(n_states);
    ofst->start = 0;
    for (size_t s = 0; s < n_states; s++) {
      std::vector<TempArc> &vec = output_states_[s]->arcs;
      for (size_t k = 0; k < vec.size(); k++) {
        const TempArc &temp_arc = vec[k];
        std::vector<int> seq;
        repository_.ConvertToVector(temp_arc.string, &seq);
        if (temp_arc.nextstate == -1) {
          int cur = (int)s;
          for (size_t i = 0; i < seq.size(); i++) {
            int next = ofst->AddState();
            ofst->arcs[cur].push_back(
                Arc(0, seq[i], i == 0 ? temp_arc.weight : LatticeWeight::One(),
                    next));
            cur = next;
          }
          ofst->finals[cur] =
              seq.size() == 0 ? temp_arc.weight : LatticeWeight::One();
        } else {
          int cur = (int)s;
          for (size_t i = 0; i + 1 < seq.size(); i++) {
            int next = ofst->AddState();
            ofst->arcs[cur].push_back(Arc(
                i == 0 ? temp_arc.ilabel : 0, seq[i],
                i == 0 ? temp_arc.weight : LatticeWeight::One(), next));
            cur = next;
          }
          ofst->arcs[cur].push_back(Arc(
              seq.size() <= 1 ? temp_arc.ilabel : 0,
              seq.size() > 0 ? seq.back() : 0,
              seq.size() <= 1 ? temp_arc.weight : LatticeWeight::One(),
              temp_arc.nextstate));
        }
      }
    }
  }

  void OutputCompact(std::vector<std::vector<CompactArc>> *out_arcs,
                     std::vector<CompactWeight> *out_finals,
                     int *out_start) {
    size_t n_states = output_states_.size();
    out_arcs->clear();
    out_arcs->resize(n_states);
    out_finals->clear();
    out_finals->resize(n_states);
    *out_start = -1;
    if (n_states == 0) return;
    *out_start = 0;
    for (size_t s = 0; s < n_states; s++) {
      std::vector<TempArc> &vec = output_states_[s]->arcs;
      for (size_t k = 0; k < vec.size(); k++) {
        const TempArc &t = vec[k];
        std::vector<int> seq;
        repository_.ConvertToVector(t.string, &seq);
        CompactWeight w;
        w.w = t.weight;
        w.seq = seq;
        if (t.nextstate == -1) {
          (*out_finals)[s] = w;
        } else {
          (*out_arcs)[s].push_back(CompactArc(t.ilabel, t.ilabel, w, t.nextstate));
        }
      }
    }
  }

  void DumpTaskLog() {
    for (size_t i = 0; i < task_log_.size(); i++)
      fprintf(stderr, "[task] %d %d\n", task_log_[i].first,
              task_log_[i].second);
  }

  void Determinize() {
    InitializeDeterminization();
    while (!queue_.empty()) {
      Task *task = queue_.top();
      queue_.pop();
      if (getenv("TASKLOG")) task_log_.push_back(
          std::make_pair(task->state, task->label));
      ProcessTransition(task->state, task->label, &(task->subset));
      delete task;
    }
  }

  std::vector<std::pair<int, int>> task_log_;

 private:
  struct Element {
    int state;
    const LatticeStringRepository::Entry *string;
    LatticeWeight weight;
    bool operator!=(const Element &other) const {
      return (state != other.state || string != other.string ||
              weight != other.weight);
    }
    bool operator>(const Element &other) const {
      return state > other.state;
    }
    bool operator<(const Element &other) const { return state < other.state; }
  };
  struct TempArc {
    int ilabel;
    const LatticeStringRepository::Entry *string;
    int nextstate;
    LatticeWeight weight;
  };
  class SubsetKey {
   public:
    size_t operator()(const std::vector<Element> *subset) const {
      size_t hash = 0, factor = 1;
      for (size_t i = 0; i < subset->size(); i++) {
        hash *= factor;
        hash += (*subset)[i].state +
                reinterpret_cast<size_t>((*subset)[i].string);
        factor *= 23531;
      }
      return hash;
    }
  };
  class SubsetEqual {
   public:
    bool operator()(const std::vector<Element> *s1,
                    const std::vector<Element> *s2) const {
      size_t sz = s1->size();
      if (sz != s2->size()) return false;
      for (size_t i = 0; i < sz; i++) {
        if ((*s1)[i].state != (*s2)[i].state ||
            (*s1)[i].string != (*s2)[i].string ||
            !ApproxEqual((*s1)[i].weight, (*s2)[i].weight, delta_))
          return false;
      }
      return true;
    }
    float delta_;
    SubsetEqual() : delta_(1.0f / 1024.0f) {}
    SubsetEqual(float delta) : delta_(delta) {}
  };
  typedef std::unordered_map<const std::vector<Element> *, int, SubsetKey,
                              SubsetEqual> MinimalSubsetHash;
  typedef std::unordered_map<const std::vector<Element> *, Element, SubsetKey,
                             SubsetEqual> InitialSubsetHash;

  struct OutputState {
    std::vector<Element> minimal_subset;
    std::vector<TempArc> arcs;
    double forward_cost;
  };
  struct Task {
    int state;
    int label;
    std::vector<Element> subset;
    double priority_cost;
  };
  struct TaskCompare {
    bool operator()(const Task *t1, const Task *t2) const {
      return (t1->priority_cost > t2->priority_cost);
    }
  };

  int IsIsymbolOrFinal(int state) {
    if ((int)isymbol_or_final_.size() <= state)
      isymbol_or_final_.resize(state + 1, (char)0);
    if (isymbol_or_final_[state] != 0) return isymbol_or_final_[state] - 1;
    int ans = 0;
    if (ifst_.finals[state] != LatticeWeight::Zero()) ans = 1;
    if (!ans) {
      for (size_t k = 0; k < ifst_.arcs[state].size(); k++) {
        const Arc &arc = ifst_.arcs[state][k];
        if (arc.ilabel != 0 && arc.weight != LatticeWeight::Zero()) {
          ans = 1;
          break;
        }
      }
    }
    isymbol_or_final_[state] = (char)(ans + 1);
    return ans;
  }

  void ComputeBackwardWeight() {
    backward_costs_.resize(ifst_.NumStates());
    for (int s = ifst_.NumStates() - 1; s >= 0; s--) {
      double cost = ConvertToCost(ifst_.finals[s]);
      for (size_t k = 0; k < ifst_.arcs[s].size(); k++) {
        const Arc &arc = ifst_.arcs[s][k];
        double c = ConvertToCost(arc.weight) + backward_costs_[arc.nextstate];
        if (c < cost) cost = c;
      }
      backward_costs_[s] = cost;
    }
    cutoff_ = backward_costs_[ifst_.start] + beam_;
  }

  void EpsilonClosure(std::vector<Element> *subset) {
    std::priority_queue<Element, std::vector<Element>,
                        std::greater<Element>> queue;
    std::unordered_map<int, Element> cur_subset;
    for (size_t i = 0; i < subset->size(); i++) {
      queue.push((*subset)[i]);
      cur_subset[(*subset)[i].state] = (*subset)[i];
    }
    bool replaced_elems = false;
    while (queue.size() != 0) {
      Element elem = queue.top();
      queue.pop();
      if (replaced_elems && cur_subset[elem.state] != elem) continue;
      for (size_t k = 0; k < ifst_.arcs[elem.state].size(); k++) {
        const Arc &arc = ifst_.arcs[elem.state][k];
        // sorted == false at determinize time (InsertPhones' SetValue clears
        // the cached kILabelSorted bit): skip non-eps arcs without breaking.
        if (arc.ilabel != 0) continue;
        if (arc.weight == LatticeWeight::Zero()) continue;
        Element next_elem;
        next_elem.state = arc.nextstate;
        next_elem.weight = Times(elem.weight, arc.weight);
        std::unordered_map<int, Element>::iterator iter =
            cur_subset.find(next_elem.state);
        if (iter == cur_subset.end()) {
          next_elem.string = (arc.olabel == 0
                                  ? elem.string
                                  : repository_.Successor(elem.string,
                                                           arc.olabel));
          cur_subset[next_elem.state] = next_elem;
          queue.push(next_elem);
        } else {
          int comp = ::Compare(next_elem.weight, iter->second.weight);
          if (comp == 0) {
            next_elem.string = (arc.olabel == 0
                                    ? elem.string
                                    : repository_.Successor(elem.string,
                                                           arc.olabel));
            comp = Compare(next_elem.weight, next_elem.string,
                           iter->second.weight, iter->second.string);
          }
          if (comp == 1) {
            next_elem.string = (arc.olabel == 0
                                    ? elem.string
                                    : repository_.Successor(elem.string,
                                                           arc.olabel));
            iter->second.string = next_elem.string;
            iter->second.weight = next_elem.weight;
            queue.push(next_elem);
            replaced_elems = true;
          }
        }
      }
    }
    // Fork: no std::sort here; copy out in map order (libc++ iterates in
    // reverse insertion order).
    subset->clear();
    subset->reserve(cur_subset.size());
    for (std::unordered_map<int, Element>::iterator iter =
             cur_subset.begin();
         iter != cur_subset.end(); ++iter)
      subset->push_back(iter->second);
  }

  int Compare(const LatticeWeight &a_w, const LatticeStringRepository::Entry
                                        *a_str,
              const LatticeWeight &b_w,
              const LatticeStringRepository::Entry *b_str) {
    int weight_comp = ::Compare(a_w, b_w);
    if (weight_comp != 0) return weight_comp;
    if (a_str == b_str) return 0;
    std::vector<int> a_vec, b_vec;
    repository_.ConvertToVector(a_str, &a_vec);
    repository_.ConvertToVector(b_str, &b_vec);
    int a_len = (int)a_vec.size(), b_len = (int)b_vec.size();
    if (a_len > b_len) return -1;
    else if (a_len < b_len) return 1;
    for (int i = 0; i < a_len; i++) {
      if (a_vec[i] < b_vec[i]) return -1;
      else if (a_vec[i] > b_vec[i]) return 1;
    }
    return 0;
  }

  void ProcessFinal(int output_state_id) {
    OutputState &state = *(output_states_[output_state_id]);
    std::vector<Element> &minimal_subset = state.minimal_subset;
    const LatticeStringRepository::Entry *final_string =
        repository_.EmptyString();
    LatticeWeight final_weight = LatticeWeight::Zero();
    bool is_final = false;
    for (size_t i = 0; i < minimal_subset.size(); i++) {
      const Element &elem = minimal_subset[i];
      LatticeWeight this_final_weight = Times(elem.weight, ifst_.finals[elem.state]);
      const LatticeStringRepository::Entry *this_final_string = elem.string;
      if (this_final_weight != LatticeWeight::Zero() &&
          (!is_final || Compare(this_final_weight, this_final_string,
                                final_weight, final_string) == 1)) {
        is_final = true;
        final_weight = this_final_weight;
        final_string = this_final_string;
      }
    }
    if (is_final &&
        ConvertToCost(final_weight) + state.forward_cost <= cutoff_) {
      TempArc temp_arc;
      temp_arc.ilabel = 0;
      temp_arc.nextstate = -1;
      temp_arc.string = final_string;
      temp_arc.weight = final_weight;
      state.arcs.push_back(temp_arc);
    }
  }

  void NormalizeSubset(std::vector<Element> *elems, LatticeWeight *tot_weight,
                       const LatticeStringRepository::Entry **common_str) {
    if (elems->empty()) {
      *common_str = repository_.EmptyString();
      *tot_weight = LatticeWeight::Zero();
      return;
    }
    size_t size = elems->size();
    std::vector<int> common_prefix;
    repository_.ConvertToVector((*elems)[0].string, &common_prefix);
    LatticeWeight weight = (*elems)[0].weight;
    for (size_t i = 1; i < size; i++) {
      weight = Plus(weight, (*elems)[i].weight);
      repository_.ReduceToCommonPrefix((*elems)[i].string, &common_prefix);
    }
    size_t prefix_len = common_prefix.size();
    for (size_t i = 0; i < size; i++) {
      (*elems)[i].weight = Divide((*elems)[i].weight, weight);
      (*elems)[i].string =
          repository_.RemovePrefix((*elems)[i].string, prefix_len);
    }
    *common_str = repository_.ConvertFromVector(common_prefix);
    *tot_weight = weight;
  }

  void MakeSubsetUnique(std::vector<Element> *subset) {
    size_t cur_in = 0, cur_out = 0, end = subset->size();
    while (cur_in != end) {
      if (cur_in != cur_out) (*subset)[cur_out] = (*subset)[cur_in];
      cur_in++;
      while (cur_in != end &&
             (*subset)[cur_in].state == (*subset)[cur_out].state) {
        if (Compare((*subset)[cur_in].weight, (*subset)[cur_in].string,
                    (*subset)[cur_out].weight, (*subset)[cur_out].string) ==
            1) {
          (*subset)[cur_out].string = (*subset)[cur_in].string;
          (*subset)[cur_out].weight = (*subset)[cur_in].weight;
        }
        cur_in++;
      }
      cur_out++;
    }
    subset->resize(cur_out);
  }

  int MinimalToStateIdProbe(const std::vector<Element> &subset) {
    MinimalSubsetHash::const_iterator iter = minimal_hash_.find(&subset);
    if (iter != minimal_hash_.end()) return iter->second;
    return -1;
  }

  int MinimalToStateId(const std::vector<Element> &subset,
                      const double forward_cost) {
    MinimalSubsetHash::const_iterator iter = minimal_hash_.find(&subset);
    if (iter != minimal_hash_.end()) {
      // Fork behavior (validated against the binary): the minimal-hash hit
      // does NOT return the existing state.  The forward-cost check only
      // emits the KALDI_WARN; every branch falls through to the create
      // path below, so merging happens exclusively via the initial hash.
      int state_id = iter->second;
      const OutputState *state = output_states_[state_id];
      if (forward_cost < state->forward_cost - 0.1) {
        fprintf(stderr,
                "[warn] new cost %g < stored %g (subset of %d elements)\n",
                forward_cost, state->forward_cost, (int)subset.size());
      }
    }
    int state_id = (int)output_states_.size();
    OutputState *new_state = new OutputState();
    new_state->minimal_subset = subset;
    new_state->forward_cost = forward_cost;
    minimal_hash_[&(new_state->minimal_subset)] = state_id;
    output_states_.push_back(new_state);
    ProcessFinal(state_id);
    ProcessTransitions(state_id);
    return state_id;
  }

  int InitialToStateId(const std::vector<Element> &subset_in,
                       double forward_cost, LatticeWeight *remaining_weight,
                       const LatticeStringRepository::Entry **common_prefix) {
    InitialSubsetHash::const_iterator iter = initial_hash_.find(&subset_in);
    if (iter != initial_hash_.end()) {
      const Element &elem = iter->second;
      *remaining_weight = elem.weight;
      *common_prefix = elem.string;
      return elem.state;
    }
    std::vector<Element> subset(subset_in);
    EpsilonClosure(&subset);
    ConvertToMinimal(&subset);
    Element elem;
    NormalizeSubset(&subset, &elem.weight, &elem.string);
    forward_cost += ConvertToCost(elem.weight);
    int ans = MinimalToStateId(subset, forward_cost);
    *remaining_weight = elem.weight;
    *common_prefix = elem.string;
    std::vector<Element> *stored = new std::vector<Element>(subset_in);
    elem.state = ans;
    initial_hash_[stored] = elem;
    return ans;
  }

  class PairComparator {
   public:
    bool operator()(const std::pair<int, Element> &p1,
                    const std::pair<int, Element> &p2) {
      if (p1.first < p2.first) return true;
      else if (p1.first > p2.first) return false;
      else return p1.second.state < p2.second.state;
    }
  };

  void ProcessTransitions(int output_state_id) {
    const std::vector<Element> &minimal_subset =
        output_states_[output_state_id]->minimal_subset;
    std::vector<std::pair<int, Element>> all_elems;
    for (size_t i = 0; i < minimal_subset.size(); i++) {
      const Element &elem = minimal_subset[i];
      for (size_t k = 0; k < ifst_.arcs[elem.state].size(); k++) {
        const Arc &arc = ifst_.arcs[elem.state][k];
        if (arc.ilabel != 0 && arc.weight != LatticeWeight::Zero()) {
          std::pair<int, Element> this_pr;
          this_pr.first = arc.ilabel;
          Element &next_elem = this_pr.second;
          next_elem.state = arc.nextstate;
          next_elem.weight = Times(elem.weight, arc.weight);
          next_elem.string = (arc.olabel == 0
                                  ? elem.string
                                  : repository_.Successor(elem.string,
                                                         arc.olabel));
          all_elems.push_back(this_pr);
        }
      }
    }
    PairComparator pc;
    std::sort(all_elems.begin(), all_elems.end(), pc);
    size_t cur = 0, end = all_elems.size();
    while (cur != end) {
      Task *task = new Task;
      int ilabel = all_elems[cur].first;
      task->state = output_state_id;
      task->priority_cost = std::numeric_limits<double>::infinity();
      task->label = ilabel;
      while (cur < end && all_elems[cur].first == ilabel) {
        task->subset.push_back(all_elems[cur].second);
        const Element &element = all_elems[cur].second;
        task->priority_cost =
            std::min(task->priority_cost,
                     ConvertToCost(element.weight) +
                         backward_costs_[element.state]);
        cur++;
      }
      task->priority_cost += output_states_[output_state_id]->forward_cost;
      if (task->priority_cost > cutoff_) {
        delete task;
      } else {
        MakeSubsetUnique(&(task->subset));
        queue_.push(task);
      }
    }
  }

  void ProcessTransition(int ostate_id, int ilabel,
                         std::vector<Element> *subset) {
    double forward_cost = output_states_[ostate_id]->forward_cost;
    const LatticeStringRepository::Entry *common_str;
    LatticeWeight tot_weight;
    NormalizeSubset(subset, &tot_weight, &common_str);
    forward_cost += ConvertToCost(tot_weight);
    int nextstate;
    {
      LatticeWeight next_tot_weight;
      const LatticeStringRepository::Entry *next_common_str;
      if (getenv("FPDEBUG") &&
          (ilabel == 362893 || ilabel == 362603)) {
        fprintf(stderr,
                "[pt %d/%d] normalized subset:", ostate_id, ilabel);
        for (size_t i = 0; i < subset->size(); i++) {
          std::vector<int> v;
          repository_.ConvertToVector((*subset)[i].string, &v);
          fprintf(stderr, " (st=%d str=%zu w=(%g,%g))", (*subset)[i].state,
                  v.size(), (*subset)[i].weight.value1,
                  (*subset)[i].weight.value2);
        }
        fprintf(stderr, "\n");
        std::vector<Element> probe(*subset);
        EpsilonClosure(&probe);
        fprintf(stderr, "[pt %d/%d] closure:", ostate_id, ilabel);
        for (size_t i = 0; i < probe.size(); i++) {
          std::vector<int> v;
          repository_.ConvertToVector(probe[i].string, &v);
          fprintf(stderr, " (st=%d slen=%zu w=(%g,%g))", probe[i].state,
                  v.size(), probe[i].weight.value1, probe[i].weight.value2);
        }
        fprintf(stderr, "\n");
        ConvertToMinimal(&probe);
        LatticeWeight w2;
        const LatticeStringRepository::Entry *s2;
        NormalizeSubset(&probe, &w2, &s2);
        fprintf(stderr, "[pt %d/%d] minimal:", ostate_id, ilabel);
        for (size_t i = 0; i < probe.size(); i++) {
          std::vector<int> v;
          repository_.ConvertToVector(probe[i].string, &v);
          fprintf(stderr, " (st=%d slen=%zu w=(%g,%g))", probe[i].state,
                  v.size(), probe[i].weight.value1, probe[i].weight.value2);
        }
        fprintf(stderr, "  hash-lookup state=%d\n",
                MinimalToStateIdProbe(probe));
      }
      nextstate = InitialToStateId(*subset, forward_cost, &next_tot_weight,
                                   &next_common_str);
      common_str = repository_.Concatenate(common_str, next_common_str);
      tot_weight = Times(tot_weight, next_tot_weight);
    }
    TempArc temp_arc;
    temp_arc.ilabel = ilabel;
    temp_arc.nextstate = nextstate;
    temp_arc.string = common_str;
    temp_arc.weight = tot_weight;
    output_states_[ostate_id]->arcs.push_back(temp_arc);
  }

  void InitializeDeterminization() {
    ComputeBackwardWeight();
    int start = ifst_.start;
    std::vector<Element> subset(1);
    subset[0].state = start;
    subset[0].weight = LatticeWeight::One();
    subset[0].string = repository_.EmptyString();
    EpsilonClosure(&subset);
    ConvertToMinimal(&subset);
    OutputState *initial_state = new OutputState();
    initial_state->minimal_subset = subset;
    initial_state->forward_cost = 0;
    minimal_hash_[&(initial_state->minimal_subset)] = 0;
    output_states_.push_back(initial_state);
    ProcessFinal(0);
    ProcessTransitions(0);
  }

  void ConvertToMinimal(std::vector<Element> *subset) {
    size_t cur_in = 0, cur_out = 0, end = subset->size();
    while (cur_in != end) {
      if (IsIsymbolOrFinal((*subset)[cur_in].state)) {
        (*subset)[cur_out] = (*subset)[cur_in];
        cur_out++;
      }
      cur_in++;
    }
    subset->resize(cur_out);
  }

  const VectorFst &ifst_;
  std::vector<double> backward_costs_;
  double beam_;
  double cutoff_;
  float delta_;
  std::vector<OutputState *> output_states_;
  std::vector<char> isymbol_or_final_;
  std::priority_queue<Task *, std::vector<Task *>, TaskCompare> queue_;
  MinimalSubsetHash minimal_hash_;
  InitialSubsetHash initial_hash_;
  LatticeStringRepository repository_;
};

// ---------------------------------------------------------------------------
// Pipeline: TopSort (OpenFst DfsVisit + StateSort semantics), ArcSort,
// InsertPhones, DeletePhones.

static bool TopSortFst(VectorFst *fst) {
  // TopOrderVisitor via DfsVisit (OpenFst 1.5.3 dfs-visit.h): the first tree
  // roots at the start state; the next roots scan 0..n-1 skipping visited.
  int n = fst->NumStates();
  std::vector<int> order;
  std::vector<char> color(n, 0);
  bool acyclic = true;
  int root = fst->start;
  while (root >= 0 && root < n) {
    if (color[root] != 0) {
      root = (root == fst->start) ? 0 : root + 1;
      while (root < n && color[root] != 0) root++;
      continue;
    }
    color[root] = 1;
    std::vector<std::pair<int, size_t>> stack;
    stack.push_back(std::make_pair(root, (size_t)0));
    while (!stack.empty()) {
      int s = stack.back().first;
      size_t idx = stack.back().second;
      const std::vector<Arc> &arcs = fst->arcs[s];
      if (idx >= arcs.size()) {
        color[s] = 2;
        order.push_back(s);
        stack.pop_back();
        // The parent's iterator sits on the arc leading to s while s was
        // being processed (OpenFst DfsVisit); advance it past that arc now.
        if (!stack.empty()) stack.back().second++;
        continue;
      }
      int next = arcs[idx].nextstate;
      if (color[next] == 0) {
        color[next] = 1;
        stack.push_back(std::make_pair(next, (size_t)0));
        // Do NOT advance the parent's index: it stays on this arc until the
        // child subtree finishes.
      } else {
        stack.back().second++;
        if (color[next] == 1) acyclic = false;
      }
    }
    root = (root == fst->start) ? 0 : root + 1;
    while (root < n && color[root] != 0) root++;
  }
  if (!acyclic) return false;
  fprintf(stderr, "[topsort] n=%d visited=%zu start=%d order_front=%d order_back=%d\n",
          n, order.size(), fst->start,
          order.empty() ? -1 : order.front(),
          order.empty() ? -1 : order.back());
  // order lists states in finishing order; order[old] = new position, with
  // the first finished state getting the LAST position.
  std::vector<int> newid(n);
  for (size_t i = 0; i < order.size(); i++)
    newid[order[order.size() - 1 - i]] = (int)i;
  std::vector<std::vector<Arc>> new_arcs(n);
  std::vector<LatticeWeight> new_finals(n);
  for (int s = 0; s < n; s++) {
    new_arcs[newid[s]] = fst->arcs[s];
    new_finals[newid[s]] = fst->finals[s];
    for (size_t k = 0; k < new_arcs[newid[s]].size(); k++)
      new_arcs[newid[s]][k].nextstate = newid[new_arcs[newid[s]][k].nextstate];
  }
  fst->arcs.swap(new_arcs);
  fst->finals.swap(new_finals);
  fst->start = newid[fst->start];
  return true;
}

static int TidToPhone(int tid) { return (tid + 1) / 2; }
static bool TidIsSelfLoop(int tid) { return (tid % 2) == 1; }
static int TidToHmmState(int tid) { return 0; }

static int HighestNumberedInputSymbol(const VectorFst &fst) {
  int highest = 0;
  for (size_t s = 0; s < fst.arcs.size(); s++)
    for (size_t k = 0; k < fst.arcs[s].size(); k++)
      if (fst.arcs[s][k].ilabel > highest) highest = fst.arcs[s][k].ilabel;
  return highest;
}

static int InsertPhones(VectorFst *fst) {
  int first_phone_label = HighestNumberedInputSymbol(*fst) + 1;
  int state = 0;
  while (state < (int)fst->arcs.size()) {
    if (state != fst->start) {
      std::vector<Arc> &arcs = fst->arcs[state];
      for (size_t i = 0; i < arcs.size(); i++) {
        Arc arc = arcs[i];
        if (arc.olabel != 0 && TidToHmmState(arc.olabel) == 0 &&
            !TidIsSelfLoop(arc.olabel)) {
          int phone = TidToPhone(arc.olabel);
          if (arc.ilabel == 0) {
            arc.ilabel = first_phone_label + phone;
            arcs[i] = arc;
          } else {
            int additional = fst->AddState();
            int next = arc.nextstate;
            arc.nextstate = additional;
            arcs[i] = arc;
            fst->arcs[additional].push_back(
                Arc(first_phone_label + phone, 0, LatticeWeight::One(), next));
          }
        } else {
          arcs[i] = arc;
        }
      }
    }
    state++;
  }
  return first_phone_label;
}

static void DeletePhones(VectorFst *fst, int first_phone_label) {
  for (size_t s = 0; s < fst->arcs.size(); s++) {
    for (size_t i = 0; i < fst->arcs[s].size(); i++) {
      if (fst->arcs[s][i].ilabel >= first_phone_label)
        fst->arcs[s][i].ilabel = 0;
    }
  }
}

static void InvertFst(VectorFst *fst) {
  for (size_t s = 0; s < fst->arcs.size(); s++)
    for (size_t i = 0; i < fst->arcs[s].size(); i++) {
      Arc &arc = fst->arcs[s][i];
      int tmp = arc.ilabel;
      arc.ilabel = arc.olabel;
      arc.olabel = tmp;
    }
}

struct ILabelLess {
  bool operator()(const Arc &a, const Arc &b) const {
    return a.ilabel < b.ilabel;
  }
};

static void ArcSortILabel(VectorFst *fst) {
  for (size_t s = 0; s < fst->arcs.size(); s++)
    std::sort(fst->arcs[s].begin(), fst->arcs[s].end(), ILabelLess());
}

static bool LoadRawlat(const char *path, VectorFst *fst) {
  FILE *f = fopen(path, "r");
  if (!f) return false;
  int n, start;
  if (fscanf(f, "%d %d", &n, &start) != 2) return false;
  fst->Resize(n);
  fst->start = start;
  char kind[8];
  while (fscanf(f, "%7s", kind) == 1) {
    if (!strcmp(kind, "A")) {
      int s, il, ol, nx;
      double w1, w2;
      if (fscanf(f, "%d %d %d %lf %lf %d", &s, &il, &ol, &w1, &w2, &nx) != 6)
        break;
      fst->arcs[s].push_back(
          Arc(il, ol, LatticeWeight((BaseType)w1, (BaseType)w2), nx));
    } else if (!strcmp(kind, "F")) {
      int s;
      double w1, w2;
      if (fscanf(f, "%d %lf %lf", &s, &w1, &w2) != 3) break;
      fst->finals[s] = LatticeWeight((BaseType)w1, (BaseType)w2);
    } else {
      break;
    }
  }
  fclose(f);
  return true;
}

static void DumpFst(const char *path, const VectorFst &fst) {
  FILE *f = fopen(path, "w");
  fprintf(f, "%d %d\n", fst.NumStates(), fst.start);
  for (int s = 0; s < fst.NumStates(); s++) {
    if (fst.finals[s] != LatticeWeight::Zero())
      fprintf(f, "F %d %.9g %.9g\n", s, fst.finals[s].value1,
              fst.finals[s].value2);
    for (size_t k = 0; k < fst.arcs[s].size(); k++) {
      const Arc &a = fst.arcs[s][k];
      fprintf(f, "A %d %d %d %.9g %.9g %d\n", s, a.ilabel, a.olabel,
              a.weight.value1, a.weight.value2, a.nextstate);
    }
  }
  fclose(f);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s RAWLAT OUT\n", argv[0]);
    return 1;
  }
  VectorFst fst;
  if (!LoadRawlat(argv[1], &fst)) {
    fprintf(stderr, "load failed\n");
    return 1;
  }
  fprintf(stderr, "raw: %d states\n", fst.NumStates());
  InvertFst(&fst);
  if (!TopSortFst(&fst)) {
    fprintf(stderr, "topsort failed\n");
    return 1;
  }
  ArcSortILabel(&fst);
  int first_phone_label = InsertPhones(&fst);
  if (!TopSortFst(&fst)) {
    fprintf(stderr, "topsort after insert failed\n");
    return 1;
  }
  if (getenv("FPDUMPINPUT")) DumpFst(getenv("FPDUMPINPUT"), fst);
  LatticeDeterminizerPruned det(fst, 5.0, 1.0f / 1024.0f);
  det.Determinize();
  VectorFst out = fst;
  det.Output(&out);
  if (argc > 3) DumpFst(argv[3], out);  // pre-DeletePhones form
  DeletePhones(&out, first_phone_label);
  if (!TopSortFst(&out)) {
    fprintf(stderr, "final topsort failed\n");
    return 1;
  }
  DumpFst(argv[2], out);
  fprintf(stderr, "wrote %s (%d states)\n", argv[2], out.NumStates());

  // Second determinization (word level) with the same fork semantics.
  LatticeDeterminizerPruned det2(out, 5.0, 1.0f / 1024.0f);
  det2.Determinize();
  det2.DumpTaskLog();
  std::vector<std::vector<CompactArc>> carcs;
  std::vector<CompactWeight> cfinals;
  int cstart;
  det2.OutputCompact(&carcs, &cfinals, &cstart);
  {
    size_t total_arcs = 0;
    for (size_t s = 0; s < carcs.size(); s++) total_arcs += carcs[s].size();
    fprintf(stderr, "pass2: %d states, %d arcs\n", (int)carcs.size(),
            (int)total_arcs);
  }
  // Compact-lattice dump: C s il ol w1 w2 nseq seq... dst / CF s w1 w2 nseq seq...
  FILE *cf = fopen("/tmp/fpreplay-0039-compact.txt", "w");
  fprintf(cf, "%d %d\n", (int)carcs.size(), cstart);
  for (size_t s = 0; s < carcs.size(); s++) {
    if (cfinals[s].w != LatticeWeight::Zero())
      fprintf(cf, "CF %zu %.9g %.9g %zu %s\n", s, cfinals[s].w.value1,
              cfinals[s].w.value2, cfinals[s].seq.size(),
              [&] {
                std::string r;
                for (size_t i = 0; i < cfinals[s].seq.size(); i++) {
                  if (i) r += ",";
                  r += std::to_string(cfinals[s].seq[i]);
                }
                return r;
              }()
                  .c_str());
    for (size_t k = 0; k < carcs[s].size(); k++) {
      const CompactArc &a = carcs[s][k];
      std::string r;
      for (size_t i = 0; i < a.weight.seq.size(); i++) {
        if (i) r += ",";
        r += std::to_string(a.weight.seq[i]);
      }
      fprintf(cf, "C %zu %d %d %.9g %.9g %zu %s %d\n", s, a.ilabel,
              a.olabel, a.weight.w.value1, a.weight.w.value2,
              a.weight.seq.size(), r.c_str(), a.nextstate);
    }
  }
  fclose(cf);
  fprintf(stderr, "wrote /tmp/fpreplay-0039-compact.txt\n");
  return 0;
}
