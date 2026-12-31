"""What a network's inputs do for it: ablation reports for a checkpoint.

    python -m interp.ablation CHECKPOINT

plays games of a 1889 checkpoint (input layout 3) against itself, hides one group
of inputs at a time over a sample of their positions, and writes how far the
network's choices and its predicted results move: an HTML page for people, and
a markdown file with the same numbers for agents. ``interp.measure`` hides,
measures, and averages; ``interp.g1889`` has the game's groups and positions;
``interp.report`` writes the two files.

**How a group is hidden.**

- *Swapped* (the default): its inputs take the values that they have in another
  position, of another game but with the same decision type, player count, and quarter
  of the game. The network sees values that occur, but about the wrong
  position. A choice's inputs come from a position that offers the same choice.
- *Zeroed*: its inputs become 0. That can be a value that the network never saw,
  so this may overstate what a group does.

**How to read the numbers.**

- *Choices that change* is the share of the policy, at temperature 1, that moves to other
  choices: 5% is one decision in twenty made otherwise. *KL* is the same
  comparison in nats, where a choice that becomes much less likely weighs more.
- *Shift of the predicted results* is the root mean square change of the critic's
  prediction for a player, on the scale of the results, where first and last place are
  about 2 apart. The *rise in the critic's error*, against how the games really ended,
  is noisy: the positions of a game share one ending, and there are few games.
- **A changed choice is not a lost point.** The other choice may be as good, or
  better. Only games between networks tell what an input is worth.
- **Reliance is not value.** A network can lean on an input that it could do without, had
  it been trained without it, and an input that hardly moves it now may have
  helped it to learn.
- **Inputs that say nearly the same thing cover for each other:** hiding either alone
  looks harmless. The families hide several such groups at once. A family can also come out
  below one of its groups: swapped together they agree with each other, while a
  group swapped alone contradicts the rest.
- Every number is a mean over positions, weighted by how often such decisions occur. Its
  standard error (on hover, and beside the totals in the markdown) is over the
  games, since the positions of one game are alike. It leaves out the luck in which donors were drawn.
"""
