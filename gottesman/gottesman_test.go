package gottesman

import (
	"flag"
	"fmt"
	"log"
	"testing"

	"github.com/fumin/learn/q"
)

func TestGottesman_3_3_3_distance(t *testing.T) {
	tests := []struct {
		stabilizer [][]*q.Dense
		distance   int
	}{
		// Table 3.3.
		{
			stabilizer: [][]*q.Dense{
				{X, X, X, X},
				{Z, Z, Z, Z},
			},
			distance: 2,
		},
		// Five qubit code.
		{
			stabilizer: [][]*q.Dense{
				{X, Z, Z, X, I},
				{I, X, Z, Z, X},
				{X, I, X, Z, Z},
				{Z, X, I, X, Z},
			},
			distance: 3,
		},
		// Table 5.1.
		{
			stabilizer: [][]*q.Dense{
				{Z, Z, Z, Z, I, I, I},
				{Z, Z, I, I, Z, Z, I},
				{Z, I, Z, I, Z, I, Z},
				{X, X, X, X, I, I, I},
				{X, X, I, I, X, X, I},
				{X, I, X, I, X, I, X},
			},
			distance: 3,
		},
		// Shor's nine qubit code.
		{
			stabilizer: [][]*q.Dense{
				{Z, Z, I, I, I, I, I, I, I},
				{I, Z, Z, I, I, I, I, I, I},
				{I, I, I, Z, Z, I, I, I, I},
				{I, I, I, I, Z, Z, I, I, I},
				{I, I, I, I, I, I, Z, Z, I},
				{I, I, I, I, I, I, I, Z, Z},
				{X, X, X, X, X, X, I, I, I},
				{I, I, I, X, X, X, X, X, X},
			},
			distance: 3,
		},
	}
	for i, test := range tests {
		t.Run(fmt.Sprintf("%d", i), func(t *testing.T) {
			if got := eccDistance(test.stabilizer); got != test.distance {
				t.Errorf("%d want %d", got, test.distance)
			}
		})
	}
}

// Surviving as a Quantum Computer in a Classical World, Daniel Gottesman
func TestGottesman_3_3_2_5qubit(t *testing.T) {
	g0 := []*q.Dense{X, Z, Z, X, I}
	var one *q.Dense
	for i := range g0 {
		one = 𐌈(one, q.Sys(I, i+1))
	}
	var gens []*q.Dense
	projector := I
	for range len(g0) - 1 {
		for i := range g0 {
			g0[i] = q.Sys(g0[i], i+1)
		}
		g := q.Dot(g0...)
		gens = append(gens, g)

		p := g.Add(1, one).Mul(1. / 2)
		projector = q.Dot(projector, p)

		last := g0[len(g0)-1]
		copy(g0[1:], g0[:len(g0)-1])
		g0[0] = last
	}

	ψ0B := q.Dot(projector, q.NewKet(1, "00000"))
	ψ0B = ψ0B.Mul(complex(1/ψ0B.D.FrobeniusNorm(), 0))
	ψ0BWant := q.NewKet(1, "00000", 1, "10010", 1, "01001", -1, "11011", 1, "10100", -1, "00110", -1, "11101", -1, "01111", 1, "01010", -1, "11000", -1, "00011", -1, "10001", -1, "11110", -1, "01100", -1, "10111", 1, "00101")
	if err := ψ0B.Equal(ψ0BWant, 1e-6); err != nil {
		t.Errorf("%+v", err)
	}

	ψ1B := q.Dot(projector, q.NewKet(1, "11111"))
	ψ1B = ψ1B.Mul(complex(1/ψ1B.D.FrobeniusNorm(), 0))
	ψ1BWant := q.NewKet(1, "11111", 1, "01101", 1, "10110", -1, "00100", 1, "01011", -1, "11001", -1, "00010", -1, "10000", 1, "10101", -1, "00111", -1, "11100", -1, "01110", -1, "00001", -1, "10011", -1, "01000", 1, "11010")
	if err := ψ1B.Equal(ψ1BWant, 1e-6); err != nil {
		t.Errorf("%+v", err)
	}

	// Stabilizer states are fixed points of generators.
	for _, ψ := range []*q.Dense{ψ0B, ψ1B} {
		for _, g := range gens {
			if err := q.Dot(g, ψ).Equal(ψ, 1e-6); err != nil {
				t.Errorf("%+v", err)
			}
		}
	}
}

func TestMain(m *testing.M) {
	flag.Parse()
	log.SetFlags(log.Lmicroseconds | log.Llongfile | log.LstdFlags)

	m.Run()
}
