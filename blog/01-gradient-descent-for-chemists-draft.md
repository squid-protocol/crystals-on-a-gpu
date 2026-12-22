---
title: "How AI learns, explained with crystals"
date: 2026-12-22
description: "A chemist's guide to gradient descent, tested with simulated crystals on a home graphics card."
series: "Crystals on a GPU"
series_order: 1
status: draft
---

Candy makers use a trick every chemist would recognize. Boil sugar syrup until almost no water
is left, pour it onto a cold slab, and it sets into hard candy, which is a glass. Stop boiling
sooner, so more water stays in, let it cool undisturbed, then stir it at the right moment, and
it becomes fondant, a soft paste of tiny sugar crystals. Both start as sugar and water, and the boiling and cooling
decide which one you get.

Computer "learning" runs on a similar principle. I ran into it while trying to grow crystals out
of random dots on my home graphics card. That is the chip that draws video-game scenes, and it
also happens to be good at simulating thousands of particles at once.

## The landscape you already know

Chemists draw energy diagrams, curves with valleys and hills. Atoms settle into valleys
because valleys are low in energy, and to reach a deeper valley they first have to climb the
hill in between, which is the activation energy.

Machine learning uses the same picture with a different label on the vertical axis. A model, in
this sense, is a program whose behavior is set by a huge number of adjustable settings, such as
the system behind a chatbot or a photo app that recognizes faces. The height of the landscape
measures error, or "loss", meaning how wrong the model's answers are. Training a model means
searching for a low valley in that error landscape.

![Two identical curves with two valleys and a hill between them. The left panel is labeled Energy against the arrangement of the atoms, with a shallow valley, a deeper valley and the activation energy. The right panel is labeled Error (loss) against the model's adjustable settings, with a so-so model, a better model and a barrier.](assets/energy-vs-loss.png)

## Rolling downhill

An atom finds a valley by following the force on it, which points downhill. It moves a little,
feels the force again, and moves again.

Gradient descent follows the slope in just this way. The computer
measures the slope of the error landscape, takes a small step downhill, and repeats, often
hundreds of thousands of times. The size of each step is called the learning rate. Most large
AI models are trained with versions of this procedure, and many versions give the steps a kind
of inertia, so a search that has been heading downhill keeps rolling. Machine learning calls
that momentum.

## Getting stuck in glass

If you only ever go downhill, you stop in the first valley you reach, and it is usually a shallow one. A liquid cooled too fast does exactly this, because its
atoms get trapped in a disordered arrangement long before they find the crystal.

I saw it happen in a simulation of 2,000 dots, stand-ins for atoms, that push each other apart
like hard balls in a 3D box. For balls like these only the ratio of pressure to temperature
matters, so squeezing harder and cooling are the same knob. I counted a dot as ordered when its
nearest neighbors sat at the angles a crystal would give them. When I cooled the dots at a
constant rate, they jammed into a glass in both runs I logged, with no more order than a
liquid has.

A milder version shows up in two dimensions, where disks crystallize far more easily. There
fast cooling leaves a patchwork of tiny crystals, and slow cooling grows a few large ones.

![Two panels of 1,200 disks. Cooled fast, they end as a patchwork of tiny crystals and gray disorder. Cooled slowly, they grow three large crystals.](assets/glass-vs-crystal-2d.gif)

*The same 1,200 random disks, cooled over 1,500 steps (left) and 40,000 steps (right). Each disk
is colored by the direction its neighbors line up in, so one crystal shows as one color, and
gray disks have little or no hexagonal order. At the end, 56% of the disks on the left sit in
well-ordered surroundings, against 90% on the right (90% to 94% across three repeats).*

## Temperature, and the noise that stands in for it

Real atoms jiggle because they are warm, and now and then the jiggling kicks one over a hill
into a deeper valley. Hotter means more kicks.

Gradient descent gets its jiggle another way. To find the exact downhill direction, the computer
would have to check every example in its training data, which can mean millions of examples
for a single step. Instead it checks a small random handful, called a batch, and treats the
result as an estimate, much as a poll of a thousand people estimates how a whole country will
vote. Each handful points in a slightly different direction, so the search wobbles on its way
downhill. That wobble is the "stochastic", meaning random, in stochastic gradient descent.

The wobble acts a bit like temperature. Bigger steps or smaller handfuls make it stronger, much
as heat makes atoms jiggle harder (Smith and Le, 2018), and like heat it can shake the search
out of a narrow valley.

![Two panels showing 40 dots on a bumpy curve. Moving only downhill, most stop in shallow dips. With noise that fades over time, most end in the deepest valley.](assets/landscape-noise-cooling.gif)

*A made-up landscape with 40 searchers dropped at random. On the left they only go downhill, and
2 of 40 end in the deepest valley. On the right they also get random kicks, added by hand, that
shrink as the run "cools", and 26 of 40 end there (26 to 33 across five random starts).*

## Slow cooling finds the deeper valleys

Crystal growers beat glass by cooling slowly. While the material is hot, its atoms can still
hop out of shallow valleys, and cooling gradually gives them time to settle into the deep one
before they lose that freedom.

In 1983 the physicists Scott Kirkpatrick and C. D. Gelatt of IBM, with M. P. Vecchi, a visiting
scientist there, turned that habit into a general method for hard search problems and called
it simulated annealing. Their version
made random moves and accepted some uphill ones, more often while the temperature was high.

Training an AI model usually starts with a large learning rate, which means big, noisy steps,
and lowers the rate as training goes on, shrinking both the steps and the noise. One popular
schedule is even called cosine annealing.

I asked my program, the same downhill-with-noise search, to find the densest way to pack
spheres in eight dimensions. Mathematicians already know the winner, a famous arrangement
called E8, which Maryna Viazovska proved best in 2016. (In eight dimensions even the best packing fills only
about a quarter of space, against about three-quarters for oranges stacked in a crate.) With
4,000 steps per run, none of 64 random starting points reached E8. With the same 64 starting
points and the whole schedule stretched to 20,000 steps, 58 of them did. Over three such sets,
192 starting points in all, the short runs never found E8 and the long runs found it 176
times.

I expected the slow fading of the noise to be the secret, so I tested it. Long runs whose noise
faded as fast as in the short runs still found E8 171 times out of 192. In this problem the
lattices needed time to settle far more than they needed a gentle fade.

![Two charts of 64 lines climbing toward a dashed line marked E8. With the short schedule none reach it. With the long schedule most do, turning gold.](assets/e8-short-vs-long.gif)

*Each line is one random eight-dimensional lattice, tracked as its packing density rises
(smoothed, since the raw readings are noisy while the run is hot). Same 64 starting points in
both panels. A line turns gold when its density passes 0.25, close to E8's 0.2537. The final
counts come from identifying each finished lattice.*

## Sometimes you have to wait for a seed

Slow cooling has a limit. A liquid cooled below its freezing point, a supercooled liquid, often
stays liquid for a long time, because a crystal can only grow from a tiny seed, and seeds
form by chance. Once one appears, the crystal spreads quickly. Stirring fondant at the right
moment is a way of making seeds.

My 3D dots needed exactly this. Neither of my slow-cooling runs crystallized them. They
crystallized when I cooled them well below their freezing point and then held the temperature
steady. For the first 200,000 steps nothing seemed to happen, with only about one dot in ten
scoring as ordered, as in a liquid. Within the next 100,000 steps, two in three were.

Training runs sometimes have this shape too. A model's error sometimes stays flat for a long stretch and
then drops suddenly, so a stalled run is not always a finished one. Nobody has shown that the
cause is the same as in a crystal.

## The summarized analogy

| In chemistry | In machine learning, acts like |
|---|---|
| Energy landscape | Error ("loss") landscape |
| Force, pointing downhill | The downhill slope (the gradient) |
| Rolling to the nearest valley | Plain gradient descent |
| Glass | A poor solution the search got stuck in |
| Thermal jiggling | Noise from random batches of data |
| Slow cooling (annealing) | Lowering the learning rate during training |
| Activation energy | A barrier between solutions |
| Supercooling, then sudden crystallization | A plateau, then a sudden improvement |
| Inertia | Momentum |

## Where the analogy breaks

The noise in stochastic gradient descent comes from sampling data, and its size and direction
change in ways heat never does. Calling it a temperature is a useful picture, and only a
picture.

Large AI models also seem to get trapped less often than a glass does, because most of the
valleys their search reaches are about equally good. The bigger difference is the goal. A model
has to give good answers on data it has never seen, and reaching the very lowest point of the
training landscape can make that worse. A crystal has no such problem, since its most stable
arrangement is simply the answer.

## Where the tricks came from

Gradient descent itself came from mathematics. The French mathematician Augustin-Louis Cauchy
described it in 1847, and measuring the slope on random samples came from statistics, in a 1951
paper by Herbert Robbins and Sutton Monro. Physics lent the pictures and a few of the tools.
Simulated annealing is one, and the 2024 Nobel Prize in Physics went to John Hopfield and
Geoffrey Hinton for early learning machines built with tools from the physics of atoms and
magnets.

I've come to see a cooling liquid and a training model as two versions of one search, for a
low valley in a landscape far too big to map. That is why the chemist's picture fits so well,
even where the history doesn't line up.

---
*I wrote the simulation code with the help of an AI coding assistant. The code, logs and run
notes are at [github.com/squid-protocol/crystals-on-a-gpu](https://github.com/squid-protocol/crystals-on-a-gpu). Next, I use the same program to rediscover the densest ways
to pack spheres in up to eight dimensions.*

## Sources

- Kirkpatrick, S., Gelatt, C. D., Jr., and Vecchi, M. P. "Optimization by Simulated Annealing."
  *Science* 220, no. 4598 (May 13, 1983): 671–680. https://doi.org/10.1126/science.220.4598.671
- Smith, S. L., and Le, Q. V. "A Bayesian Perspective on Generalization and Stochastic Gradient
  Descent." ICLR 2018. https://arxiv.org/abs/1710.06451
- Cauchy, A. "Méthode générale pour la résolution des systèmes d'équations simultanées."
  *Comptes rendus hebdomadaires des séances de l'Académie des sciences* 25 (1847): 536–538.
- Robbins, H., and Monro, S. "A Stochastic Approximation Method." *Annals of Mathematical
  Statistics* 22, no. 3 (1951): 400–407. https://doi.org/10.1214/aoms/1177729586
- Viazovska, M. S. "The Sphere Packing Problem in Dimension 8." *Annals of Mathematics* 185,
  no. 3 (2017): 991–1015. https://doi.org/10.4007/annals.2017.185.3.7
- The Nobel Prize in Physics 2024, press release (Royal Swedish Academy of Sciences, October 8,
  2024). https://www.nobelprize.org/prizes/physics/2024/press-release/
- Loshchilov, I., and Hutter, F. "SGDR: Stochastic Gradient Descent with Warm Restarts." ICLR
  2017 (cosine annealing). https://arxiv.org/abs/1608.03983

<!-- Before publishing:
- [x] Review team 2026-12-22 (7 reviewers, commit 2868272); fixes applied in one pass:
      opening (salt vs sand -> one sugar, two coolings), SGD noise (batches, not added on
      purpose), IBM attribution (Vecchi in Caracas), E8 comparison rerun with the same seeds
      (results/e8_controlled.log), "one in ten ordered" removed (scoring floor), slow cooling
      vs hold made explicit, table softened to "acts like", three concessions, house style.
- [x] Owner: title kept, AI-assistance line kept, repo = squid-protocol/crystals-on-a-gpu (public).
- [x] GIFs (tools/make_gifs.py; numbers in results/run-notes-2026-12-22.md): glass vs crystal
      2D (3.7 MB), toy landscape (0.2 MB), E8 short vs long (0.5 MB).
- [ ] Before publishing on the site: consider MP4/WebM for the 3.7 MB glass GIF, plus a
      still-image fallback for reduced-motion readers.
- [x] Second fact-check on rewrite claims (fact-check-2.md): fondant vs hard candy boiled to
      different water contents; Vecchi a visiting scientist at IBM; flat minima hedged;
      "both runs I logged"; Gelatt Jr.
- [x] Review team round 2 (commit 451122b, reviews/gd-chemists-2026-12-22-r2/): stray "S"
      removed; ending reworked (Robbins-Monro; physics lent pictures and tools); "well below"
      freezing; 200k/300k timeline; E8 noise-fade control (results/e8_fast_noise_control.log,
      171/192); captions (smoothing, hand-added noise, seed ranges, polycrystal); "most stable"
      not "lowest-energy"; model and GPU defined; Viazovska and Robbins-Monro sources.
- [x] Owner 12-22: sign-off cut; table moved to the end as a recap; closing sections trimmed.
- Numbers: results/run-notes-2026-12-22.md, results/e8_controlled.log, results/hold3_test.log,
  results/cool3_test.log, results/e8_fast_noise_control.log.
-->
