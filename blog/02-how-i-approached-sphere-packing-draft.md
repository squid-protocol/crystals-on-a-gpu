---
title: "Growing the answer: a chemist's run at sphere packing"
date: 2026-12-22
description: "I asked the questions a chemist would ask, built each answer on a home graphics card, and only then checked what mathematicians already knew."
series: "Crystals on a GPU"
series_order: 2
---

How tightly can you pack identical spheres? Grocers solved the three-dimensional case by habit,
stacking oranges in a pyramid. Mathematicians announced a proof that nothing beats it in 1998,
and a computer finished checking that proof in 2014. The same question can be asked in any
number of dimensions. It has been proven for one, two, three, eight and 24 dimensions. Four
dimensions is the smallest case without an accepted proof.

During my chemistry undergrad, we learned how atoms form perfect repeating crystal lattices
when salt crystals grow. Then I heard the Quanta Podcast episode "[How an Outsider Optimized
Sphere-Packing](https://podcasts.apple.com/us/podcast/how-an-outsider-optimized-sphere-packing/id1021340531?i=1000722639448)"
(August 2025), about Boaz Klartag's new record for packing spheres in very high dimensions. I
wondered whether I could grow the answer instead of deriving it. I wrote down my questions
before reading the field, built each answer on my home graphics card, and only afterwards looked
up what was known. This post is that log, one question at a time.

I wrote the code with an AI coding assistant, and the assistant knows the field. The questions
were mine, and so were the decisions about what to try next. Some of the fixes came from what
the assistant already knew. Those include the angle-based disorder score, the long hold at one
pressure that finally grew 3D crystals, and the switch back to tiny boxes in high dimensions.
The known answers in low dimensions were the test the program had to pass before I trusted it
anywhere else.

A lattice is a pattern of dots built by copying one small tile over and over, shifted but never
turned. Seen from any dot, the pattern looks the same and faces the same way.

![Three panels of scattered dots settle into order: a row of evenly spaced dots, a hexagonal sheet, and a 3D block. A green tile then highlights the repeating unit in each.](assets/lattices-1d-2d-3d.gif)

*An illustration, not a simulation. Dots settle into lattices in one, two and three dimensions,
and the green shapes mark one repeating tile. The 3D lattice is the orange stacking, drawn
inside cubes.*

## Question 1: scatter random dots, let them relax, and look at the distances

My first idea was the test, before any physics. Each dot is the center of a ball, and balls may
touch but not overlap. Pick one dot and list how far away each of its neighbors is. In a random
cloud those distances smear out. In a crystal they bunch into sharp spikes, and every dot sees
the same spikes.

![Random dots drift into a hexagonal pattern. Beside them, a chart of neighbor distances changes from a thin smear into three spikes of six neighbors each. A tile then repeats across the pattern.](assets/random-to-lattice.gif)

*An illustration of the test, not a simulation. Lines join the gold dot to its close neighbors.
The chart counts neighbors at each distance, averaged over the dots away from the edge.*

So the program scatters dots in a box, makes them push each other apart, and squeezes the box
until they can't move. It runs 256 of these from different random starts at once.

![Two bar charts. A random cloud of dots shows a smooth smear of neighbor distances. The relaxed packing shows sharp spikes, labeled with how many neighbors sit at each distance: 12, 6, 2, 18 and so on.](assets/fingerprint-random-vs-crystal.png)

*Neighbor distances seen by each dot. Left, 2,000 random dots. Right, the densest of 64 small
3D runs, which settled into one of the two orange stackings, with 12 touching neighbors.*

The spikes landed on the textbook answers in one, two, three and four dimensions.

**What the field calls it.** Physicists call this list of distances the radial distribution
function, and mathematicians who count the dots at each distance call it a theta series. Seeing
the same surroundings from every dot isn't quite enough to make a lattice. The stacking in the
chart above, called hexagonal close packing, passes that test, but half its dots see their
surroundings turned around, so strictly it isn't a lattice.

## Question 2: do the dots only push apart, or do they need to attract too?

I assumed a crystal needs some pull between its atoms. It doesn't. Dots that only push apart,
squeezed by an outside pressure, crystallize anyway. Past a certain crowding, an orderly
arrangement leaves each ball more room to rattle than a jumbled one does, so order wins for
reasons of entropy. My small boxes end with a plain squeeze and no jiggle, so there the pressure
does the final work. In the big boxes of Question 5, entropy is the reason order appears.

**What the field calls it.** Computer simulations showed hard balls freezing in 1957 (Alder
and Wainwright; Wood and Jacobson), and the result surprised physicists at the time.

## Question 3: does it work in one to four dimensions?

Density here means the fraction of space the balls fill. A run counts as reaching the answer if
it got within 0.1% of the best-known density. In four dimensions the best-known packing is a
lattice called D4, in which each ball touches 24 others.

| Dimensions | Best density found | Best known | Runs reaching it | Arrangement |
|---|---|---|---|---|
| 1 | 1.00000 | 1.00000 | 94% to 100% | evenly spaced |
| 2 | 0.90690 | 0.90690 | 96% to 100% | hexagonal |
| 3 | 0.74048 | 0.74048 | 75% to 100% | the two orange stackings |
| 4 | 0.61684 | 0.61685 | 56% to 81% | D4 |

*256 random starts for each box size, with 1 to 8 dots per repeating box. Ranges span the box
sizes.*

In four dimensions the program found D4 every time it succeeded. Nothing it found ever beat it.

## Question 4: wait, wasn't four dimensions unsolved?

That's the difference between known and proven. D4 has been proven the densest *lattice* since
1873 (Korkine and Zolotarev), but nobody has ruled out that a cleverer irregular packing could do
better. A proof that D4 is the best of all was posted online in September 2026, and other
mathematicians haven't yet checked and accepted it. My program finds specific dense packings. If it
ever found a better one, that would settle the question, but no number of failures can prove
there isn't one.

## Question 5: can I grow a big crystal, the way real ones grow?

Small boxes of 1 to 8 dots are a shortcut. Real crystals are big, so next I simulated thousands
of dots at once. They had a temperature that falls over time, a score for how disordered each
dot's surroundings are, and a repair move. The repair heats up and melts a small ball of dots
around a messy spot, cools it again, and keeps the change only if the packing improved.

The first score failed badly. It looked only at distances, and it rated a 3D glass, a jammed
jumble with no repeating order, as ordered. Counting the angles between each dot's neighbors
fixed that. Getting a real 3D crystal also took a long wait at the right temperature, which is
the story of [the previous post](/crystals/). Once a crystal had formed, the repair move helped.
In a 4,000-dot run it was accepted in 6 of 40 tries and raised the ordered share from 68% to 78%.

I also worried that crushing dots under pressure favored glass, since real crystals grow when
free atoms wander onto a seed. So I gave the dots a gentle attraction, took away the pressure,
and let them condense in a fixed box like atoms in a cooling vapor. In two dimensions a crystal
formed on its own as the temperature dropped, and 80% of the dots ended up ordered in a
hexagonal pattern. In three dimensions, 2 of 8 runs crystallized and the other 6 stayed glassy.

**What the field calls it.** Cooling slowly is simulated annealing (1983). Reheating a patch and
keeping it only if it's better is a cousin of basin hopping (Wales and Doye, 1997), which
sometimes keeps a worse result too. Scoring the angles between neighbors is bond-orientational
order (Steinhardt, Nelson and Ronchetti, 1983). The attracting dots are Lennard-Jones atoms, the
standard model materials scientists use to study freezing.

## Question 6: can it handle more dimensions?

Big boxes of dots stop crystallizing as the dimension rises. Eight four-dimensional runs of
4,096 dots each, held at four different pressures, have gone more than 800,000 steps without
forming a crystal. That is about five hours on my graphics card.

That is a known wall, so I went back to tiny repeating boxes, where the shape of the box itself
becomes the lattice. From random starts, with long enough runs, the program found the densest
lattices in five, six and seven dimensions (D5, E6 and E7) in 59, 60 and 63 of 64 tries. In
eight dimensions it found E8, a lattice in which each ball touches 240 others, 58 times out of
64. The previous post shows why run length mattered there.

**What the field calls it.** Crystallization getting rarer in higher dimensions was measured by
van Meel, Charbonneau, Fortini and Charbonneau (2009). Searches with a small box that changes
shape were already in use, by Filion and colleagues (2009), Kallus, Elser and Gravel (2010) and
Marcotte and Torquato (2013). D5, E6 and E7 were proven the densest lattices in their dimensions
long ago (Korkine and Zolotarev, 1877; Blichfeldt, 1935, with gaps later filled by others). Maryna Viazovska proved in 2016 that E8 is
the densest packing of any kind in eight dimensions.

## Question 7: turn the best result into a perfect lattice

A simulation never ends with perfect numbers. So the program straightens each result into an
exact lattice, rounds its measurements to simple fractions, and checks the result against a
catalogue of known lattices. As a test, I fed it D4 disguised inside a skewed repeating box three
times too big, with a little noise added, and it gave back exact D4.

**What the field calls it.** The straightening step is lattice reduction, best known from the
LLL algorithm (Lenstra, Lenstra and Lovász, 1982).

## Question 8: doesn't this help with compressing data?

Compressing data often means rounding each value to the nearest point on a grid, the way a ruler
rounds a length to the nearest millimeter. When many values are rounded together, the best grids
are lattices. So I kept the approach of random starts, cooling and snapping, and changed what the
dots minimize, from wasted space to average rounding error. In three dimensions the answer
flipped. The best packing is the orange stacking, but the best rounding grid is a different
lattice, the body-centered arrangement of atoms in iron, and the program chose it in 32 of 32
runs. In eight dimensions E8 is the best known for both jobs, though the program found it in
only 2 of 32 rounding runs.

My first version of this question was about recovering bytes that go missing. That problem is
already solved. Codes such as Reed-Solomon recover lost bytes as efficiently as possible.

**What the field calls it.** Lattice quantization. Barnes and Sloane proved in 1983 that the
body-centered lattice is the best rounding lattice in three dimensions. Erik Agrell, Daniel Pook-Kolb and Bruce
Allen have used a very similar method, random starts plus gradient descent, to search for the
best rounding lattices up to 16 dimensions. E8 grids are also used to compress large language
models (QuIP#, 2024).

## What this doesn't show

Every headline number here came from tiny repeating boxes, which is closer to optimizing a shape
than to growing a crystal. Big boxes grew real crystals in two and three dimensions, and in three
only after a long wait. A box of 1 to 8 dots can only hold patterns that repeat on that scale, so
it tends to land on lattices. Matching D4 says nothing about the open question beyond this: no
repeating packing with up to 8 dots per box beat it in my runs.

## What I take from it

Nothing here is new mathematics. Every question I asked has a published answer, though I didn't
know that when I started, and every wall I hit had already been documented, usually decades ago.
Still, a chemist's intuition got surprisingly far, the known answers kept it honest, and reading
the field afterwards explained why the results came out the way they did.

My eight big 4D runs have gone more than 800,000 steps, about five hours, and none of them has
found a seed. That is the wall van Meel and his colleagues measured in 2009, met again on a home
graphics card.

The question that brought me here is still open. Four dimensions has no accepted proof, and
nobody knows whether some irregular packing beats D4. My program can't settle that as it stands,
because a box of 8 dots is too small to hold anything very irregular. The next step is bigger
boxes, the kind of search that can run for nights on a home graphics card, and I plan to let mine
do that. The code is public. If you have a graphics card sitting idle, point it at four
dimensions.

---
*The code, logs and run notes are at
[github.com/squid-protocol/crystals-on-a-gpu](https://github.com/squid-protocol/crystals-on-a-gpu).
I wrote the code with the help of an AI coding assistant.*

## Sources


- Hales, T. C. "A Proof of the Kepler Conjecture." *Annals of Mathematics* 162, no. 3 (2005):
  1065–1185. https://doi.org/10.4007/annals.2005.162.1065 (Announced 1998.)
- Viazovska, M. S. "The Sphere Packing Problem in Dimension 8." *Annals of Mathematics* 185,
  no. 3 (2017): 991–1015. https://doi.org/10.4007/annals.2017.185.3.7
- Cohn, H., Kumar, A., Miller, S. D., Radchenko, D., and Viazovska, M. "The Sphere Packing
  Problem in Dimension 24." *Annals of Mathematics* 185, no. 3 (2017): 1017–1033.
  https://doi.org/10.4007/annals.2017.185.3.8
- Korkine, A., and Zolotareff, G. "Sur les formes quadratiques." *Mathematische Annalen* 6
  (1873): 366–389. https://doi.org/10.1007/BF01442795
- Korkine, A., and Zolotareff, G. "Sur les formes quadratiques positives." *Mathematische
  Annalen* 11, no. 2 (1877): 242–292. https://doi.org/10.1007/BF01442667
- Alder, B. J., and Wainwright, T. E. "Phase Transition for a Hard Sphere System." *Journal of
  Chemical Physics* 27, no. 5 (1957): 1208–1209. https://doi.org/10.1063/1.1743957
- Wood, W. W., and Jacobson, J. D. "Preliminary Results from a Recalculation of the Monte Carlo
  Equation of State of Hard Spheres." *Journal of Chemical Physics* 27, no. 5 (1957): 1207–1208.
  https://doi.org/10.1063/1.1743956
- Kirkpatrick, S., Gelatt, C. D., Jr., and Vecchi, M. P. "Optimization by Simulated Annealing."
  *Science* 220, no. 4598 (1983): 671–680. https://doi.org/10.1126/science.220.4598.671
- Wales, D. J., and Doye, J. P. K. "Global Optimization by Basin-Hopping and the Lowest Energy
  Structures of Lennard-Jones Clusters Containing up to 110 Atoms." *Journal of Physical
  Chemistry A* 101, no. 28 (1997): 5111–5116. https://doi.org/10.1021/jp970984n
- Steinhardt, P. J., Nelson, D. R., and Ronchetti, M. "Bond-Orientational Order in Liquids and
  Glasses." *Physical Review B* 28, no. 2 (1983): 784–805. https://doi.org/10.1103/PhysRevB.28.784
- van Meel, J. A., Charbonneau, B., Fortini, A., and Charbonneau, P. "Hard-Sphere
  Crystallization Gets Rarer with Increasing Dimension." *Physical Review E* 80, no. 6 (2009):
  061110. https://doi.org/10.1103/PhysRevE.80.061110
- Kallus, Y., Elser, V., and Gravel, S. "Method for Dense Packing Discovery." *Physical Review
  E* 82, no. 5 (2010): 056707. https://doi.org/10.1103/PhysRevE.82.056707
- Marcotte, É., and Torquato, S. "Efficient Linear Programming Algorithm to Generate the
  Densest Lattice Sphere Packings." *Physical Review E* 87, no. 6 (2013): 063303.
  https://doi.org/10.1103/PhysRevE.87.063303
- Lenstra, A. K., Lenstra, H. W., Jr., and Lovász, L. "Factoring Polynomials with Rational
  Coefficients." *Mathematische Annalen* 261, no. 4 (1982): 515–534.
  https://doi.org/10.1007/BF01457454
- Agrell, E., Pook-Kolb, D., and Allen, B. "Optimization and Identification of Lattice
  Quantizers." *IEEE Transactions on Information Theory* 71, no. 8 (2025): 6490–6501.
  https://doi.org/10.1109/TIT.2025.3565218 (arXiv:2401.01799)
- Agrell, E., and Allen, B. "On the Best Lattice Quantizers." *IEEE Transactions on Information
  Theory* 69, no. 12 (2023): 7650–7658. https://doi.org/10.1109/TIT.2023.3291313
- Howlett, J. "New Sphere-Packing Record Stems From an Unexpected Source." *Quanta Magazine*,
  July 7, 2025. https://www.quantamagazine.org/new-sphere-packing-record-stems-from-an-unexpected-source-20250707/
- The Quanta Podcast. "How an Outsider Optimized Sphere-Packing." August 19, 2025.
  https://podcasts.apple.com/us/podcast/how-an-outsider-optimized-sphere-packing/id1021340531?i=1000722639448
- Tseng, A., Chee, J., Sun, Q., Kuleshov, V., and De Sa, C. "QuIP#: Even Better LLM
  Quantization with Hadamard Incoherence and Lattice Codebooks." *Proceedings of the 41st
  International Conference on Machine Learning (ICML)*, 2024. arXiv:2402.04396

- Bhattacharjee, D., Bhattacharya, U., Mandal, P., and Bhattacharya, S. "The Sphere Packing
  Problem in Dimension 4 and the Twenty-Four-Cell Conjecture." arXiv:2609.25120 (September 2026).
  Unrefereed preprint.
- Blichfeldt, H. F. "The Minimum Values of Positive Quadratic Forms in Six, Seven and Eight
  Variables." *Mathematische Zeitschrift* 39 (1935): 1–15. https://doi.org/10.1007/BF01201341
- Filion, L., Marechal, M., van Oorschot, B., Pelt, D., Smallenburg, F., and Dijkstra, M.
  "Efficient Method for Predicting Crystal Structures at Finite Temperature: Variable Box Shape
  Simulations." *Physical Review Letters* 103 (2009): 188302.
  https://doi.org/10.1103/PhysRevLett.103.188302
- Barnes, E. S., and Sloane, N. J. A. "The Optimal Lattice Quantizer in Three Dimensions." *SIAM
  Journal on Algebraic Discrete Methods* 4, no. 1 (1983): 30–41. https://doi.org/10.1137/0604005

