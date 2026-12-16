# Day 84 — A shuffled deck is almost surely an order never seen before (sources checked 2026-12-16)

- Harvey Mudd College Math Fun Facts, "Making History by Card Shuffling" — https://math.hmc.edu/funfacts/?p=226
  52! orderings, "larger than 8 x 10^67"; universe ~14 billion years old, one shuffle per second gives "not more than
  10^18" shuffles; "quite likely that any given configuration achieved through random shuffling has never appeared before";
  "after seven random riffle shuffles nearly every configuration is equally likely".
- McGill Office for Science and Society, "There are more ways to arrange a deck of cards than there are atoms on Earth"
  (Cassandra Lee, 2018) — https://www.mcgill.ca/oss/node/7151
  ~8x10^67 orders, 68 digits; "much larger than all the atoms estimated to be on Earth"; about seven riffle shuffles.
- That's Maths, "Factorial 52: A Stirling Problem" (2015) — https://thatsmaths.com/2015/12/24/factorial-52-a-stirling-problem/
  Exact 52! = 80658175170943878571660636856403766975289505440883277824000000000000 (8.07x10^67); universe ~4x10^17 s old;
  seven riffle shuffles (Bayer & Diaconis 1992).
- Fermilab Inquiring Minds, atoms in the Earth — https://fnal.gov/pub/inquiring/questions/atoms.html  → ~10^49–10^50.
- Jefferson Lab Science Education Q&A — https://education.jlab.org/qa/mathatom_05.html  → ~1.33x10^50 atoms.
- IFLScience, "Can you count all the ways to shuffle a deck of cards?" (2021) — https://www.iflscience.com/can-you-count-all-the-ways-to-shuffle-a-deck-of-cards-we-bet-you-cant-61615
  ~8x10^67 shuffles; a well-shuffled order has very likely never been laid down before.

Script choices: "about 8 x 10^67" and "68-digit" (all agree; exact value shown typed out). Earth's atoms shown as ~10^50
(Fermilab range 10^49–10^50, JLab 1.33x10^50). Universe age "~14 billion years" (HMC) and "~4x10^17 shuffles"
(That's Maths); share done computed 4x10^17 / 8.07x10^67 ≈ 5x10^-49 % → "0.000…0005%, 48 zeros after the point".
"Seven good riffle shuffles" + "almost surely brand new" (HMC, That's Maths, McGill). Chip stacks: one chip = x10
(log scale), labelled on screen.
