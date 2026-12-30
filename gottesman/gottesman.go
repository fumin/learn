package gottesman

import (
	"iter"
	"math/big"
	"slices"

	"github.com/fumin/learn/q"
	"github.com/fumin/nag"
	"github.com/fumin/nag/field"
)

var (
	I = q.One
	X = q.Aσx
	Y = q.Aσy
	Z = q.Aσz
)

func 𐌈(as ...*q.Dense) *q.Dense { return q.A𐌈(as...) }

func eccDistance(gens [][]*q.Dense) int {
	n := len(gens[0])
	gPaulies := make([][]int, len(gens))
	symplectic := make([][]*field.PrimeExt, len(gens))
	for i, ps := range gens {
		gPaulies[i] = make([]int, n)
		for j, p := range ps {
			gPaulies[i][j] = pauliIndex(p)
		}
		symplectic[i] = toSymplectic(gPaulies[i])
	}
	rank := symplecticRank(symplectic)
	// isStabilizer returns whether e belongs to the span of gens.
	// The span of gens is equivalent to the span of symplectic according to Definition 3.14.
	isStabilizer := func(e []int) bool {
		eRank := symplecticRank(slices.Concat(symplectic, [][]*field.PrimeExt{toSymplectic(e)}))
		return eRank == rank
	}

	for weight := 1; weight <= n; weight++ {
		for e := range pauliStrings(n, weight) {
			// e can be detected by g.
			if g := findAntiCommute(e, gPaulies); g != -1 {
				continue
			}
			// e is actually a code, not an error.
			if isStabilizer(e) {
				continue
			}
			return weight // e is an undetectable error.
		}
	}
	return n
}

func findAntiCommute(e []int, gs [][]int) int {
	for i, g := range gs {
		anticommute := 0
		for j := range e {
			if e[j] != 0 && g[j] != 0 && e[j] != g[j] {
				anticommute++
			}
		}
		if anticommute%2 != 0 {
			return i
		}
	}
	return -1
}

var gf2 = field.NewPrimeExtDeg(big.NewInt(2), 1)

// toSymplectic returns the symplectic representation in Definition 3.11.
func toSymplectic(paulies []int) []*field.PrimeExt {
	n := len(paulies)
	v := make([]*field.PrimeExt, 2*n)
	for i, p := range paulies {
		v[i], v[n+i] = gf2.NewZero(), gf2.NewZero()
		if p == 1 || p == 2 { // X or Y
			v[i] = gf2.NewOne()
		}
		if p == 2 || p == 3 { // Y or Z
			v[n+i] = gf2.NewOne()
		}
	}
	return v
}

func symplecticRank(vs [][]*field.PrimeExt) int {
	// Copy vs, since GaussElim modifies its argument in place.
	m := make([][]*field.PrimeExt, len(vs))
	for i, v := range vs {
		m[i] = make([]*field.PrimeExt, len(v))
		for j, x := range v {
			m[i][j] = gf2.NewZero().Set(x)
		}
	}

	rank := 0
	zero := gf2.NewZero()
	for _, row := range nag.GaussElim(m) {
		if slices.ContainsFunc(row, func(x *field.PrimeExt) bool { return !x.Equal(zero) }) {
			rank++
		}
	}
	return rank
}

var pauliMatrices = []*q.Dense{I, X, Y, Z}

func pauliIndex(p *q.Dense) int {
	i := slices.IndexFunc(pauliMatrices, func(m *q.Dense) bool { return p.Equal(m, 1e-6) == nil })
	if i == -1 {
		panic("not a Pauli matrix")
	}
	return i
}

// pauliStrings enumerates the length n strings over {0, 1, 2, 3} with exactly weight nonzero entries.
func pauliStrings(n, weight int) iter.Seq[[]int] {
	return func(yield func([]int) bool) {
		s := make([]int, n)
		// x[0], x[1], x[2] are the number of X, Y, Z.
		for x := range multiset(3, weight) {
			// Set s to the first permutation in ascending order.
			clear(s[:n-weight])
			i := n - weight
			for p, count := range x {
				for range count {
					s[i] = p + 1
					i++
				}
			}

			// Permute s until it is in descending order.
			for ok := true; ok; ok = nextPermutation(s) {
				if !yield(s) {
					return
				}
			}
		}
	}
}

// nextPermutation advances s to its next distinct permutation in lexicographic order.
// It returns false if s is already the last one.
func nextPermutation(s []int) bool {
	i := len(s) - 2
	for i >= 0 && s[i] >= s[i+1] {
		i--
	}
	if i < 0 {
		return false
	}
	j := len(s) - 1
	for s[j] <= s[i] {
		j--
	}
	s[i], s[j] = s[j], s[i]
	slices.Reverse(s[i+1:])
	return true
}

// multiset enumerates solutions of x_{0} + x_{1} + ... + x_{n-1} == k.
// x_{i} >= 0 is the number of times symbol i appears.
// https://en.wikipedia.org/wiki/Stars_and_bars_(combinatorics)
func multiset(n, k int) iter.Seq[[]int] {
	return func(yield func([]int) bool) {
		if k < 0 || n < 0 || (n == 0 && k > 0) {
			return
		}
		x := make([]int, n)
		if n == 0 {
			yield(x)
			return
		}
		x[0] = k
		for yield(x) {
			// Find the last nonzero count that can still move to the right.
			i := n - 2
			for i >= 0 && x[i] == 0 {
				i--
			}
			if i < 0 {
				return
			}

			// Move one from x[i] to x[i+1], and gather there everything on the right.
			last := x[n-1]
			x[n-1] = 0
			x[i]--
			x[i+1] = last + 1
		}
	}
}
