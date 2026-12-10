import {
  ConfusionMatrix,
  ConfusionMatrixAccumulator,
  ConfusionMatrixAggregator,
  StreamingConfusionMatrix,
  aggregateShards,
  mergeConfusionMatrices,
  type ConfusionMatrixShard,
  type Label,
} from '..';

/**
 * Reorder a matrix shard together with its labels, so that the shard presents
 * its classes in a different (possibly reversed / permuted) order.
 */
function permuteShard<T extends Label>(
  shard: { matrix: number[][]; labels: T[] },
  permutation: number[],
): { matrix: number[][]; labels: T[] } {
  const labels = permutation.map((index) => shard.labels[index]);
  const matrix = permutation.map((rowIndex) =>
    permutation.map((colIndex) => shard.matrix[rowIndex][colIndex]),
  );
  return { matrix, labels };
}

/**
 * Expand a confusion matrix (rows = actual, cols = predicted) into the list
 * of label pairs it represents.
 */
function expandPairs<T extends Label>(
  cm: ConfusionMatrix<T>,
): {
  actual: T[];
  predicted: T[];
} {
  const labels = cm.getLabels();
  const matrix = cm.getMatrix();
  const actual: T[] = [];
  const predicted: T[] = [];
  for (let i = 0; i < labels.length; i++) {
    for (let j = 0; j < labels.length; j++) {
      for (let k = 0; k < matrix[i][j]; k++) {
        actual.push(labels[i]);
        predicted.push(labels[j]);
      }
    }
  }
  return { actual, predicted };
}

/**
 * Expand a plain matrix shard (rows = actual, cols = predicted) into the list
 * of label pairs it represents, respecting cell multiplicities.
 */
function expandShardPairs<T extends Label>(shard: {
  matrix: number[][];
  labels: T[];
}): { actual: T[]; predicted: T[] } {
  const actual: T[] = [];
  const predicted: T[] = [];
  shard.matrix.forEach((row, i) => {
    row.forEach((value, j) => {
      for (let k = 0; k < value; k++) {
        actual.push(shard.labels[i]);
        predicted.push(shard.labels[j]);
      }
    });
  });
  return { actual, predicted };
}

/** Deterministic PRNG so the property tests are reproducible. */
function mulberry32(seed: number) {
  let state = seed;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function expectAllMetricsMatch(
  actual: ConfusionMatrix<Label>,
  expected: ConfusionMatrix<Label>,
  labels: Label[],
) {
  expect(actual.getTotalCount()).toBe(expected.getTotalCount());
  expect(actual.getTrueCount()).toBe(expected.getTrueCount());
  expect(actual.getFalseCount()).toBe(expected.getFalseCount());
  expect(actual.getAccuracy()).toBe(expected.getAccuracy());
  expect(actual.accuracy).toBe(expected.accuracy);
  expect(actual.total).toBe(expected.total);

  for (const label of labels) {
    expect(actual.getTruePositiveCount(label)).toBe(
      expected.getTruePositiveCount(label),
    );
    expect(actual.getTrueNegativeCount(label)).toBe(
      expected.getTrueNegativeCount(label),
    );
    expect(actual.getFalsePositiveCount(label)).toBe(
      expected.getFalsePositiveCount(label),
    );
    expect(actual.getFalseNegativeCount(label)).toBe(
      expected.getFalseNegativeCount(label),
    );
    expect(actual.getPositiveCount(label)).toBe(
      expected.getPositiveCount(label),
    );
    expect(actual.getNegativeCount(label)).toBe(
      expected.getNegativeCount(label),
    );
    expect(actual.getTruePositiveRate(label)).toBe(
      expected.getTruePositiveRate(label),
    );
    expect(actual.getTrueNegativeRate(label)).toBe(
      expected.getTrueNegativeRate(label),
    );
    expect(actual.getPositivePredictiveValue(label)).toBe(
      expected.getPositivePredictiveValue(label),
    );
    expect(actual.getNegativePredictiveValue(label)).toBe(
      expected.getNegativePredictiveValue(label),
    );
    expect(actual.getFalseNegativeRate(label)).toBe(
      expected.getFalseNegativeRate(label),
    );
    expect(actual.getFalsePositiveRate(label)).toBe(
      expected.getFalsePositiveRate(label),
    );
    expect(actual.getFalseDiscoveryRate(label)).toBe(
      expected.getFalseDiscoveryRate(label),
    );
    expect(actual.getFalseOmissionRate(label)).toBe(
      expected.getFalseOmissionRate(label),
    );
    expect(actual.getF1Score(label)).toBe(expected.getF1Score(label));
    expect(actual.getMatthewsCorrelationCoefficient(label)).toBe(
      expected.getMatthewsCorrelationCoefficient(label),
    );
    expect(actual.getInformedness(label)).toBe(expected.getInformedness(label));
    expect(actual.getMarkedness(label)).toBe(expected.getMarkedness(label));
    expect(actual.getConfusionTable(label)).toEqual(
      expected.getConfusionTable(label),
    );
  }
}

describe('ConfusionMatrixAccumulator', () => {
  // Hand-built scenario matching the task: three shards, each with only a
  // local subset of classes and inconsistent label ordering.
  const shard1 = {
    labels: ['dog', 'cat'],
    matrix: [
      [2, 1], // actual dog:  dog=2, cat=1
      [0, 3], // actual cat:  dog=0, cat=3
    ],
  };
  const shard2 = {
    labels: ['rabbit', 'cat', 'dog'],
    matrix: [
      [1, 0, 1], // rabbit: rabbit=1, cat=0, dog=1
      [0, 2, 0], // cat:    rabbit=0, cat=2, dog=0
      [1, 0, 0], // dog:    rabbit=1, cat=0, dog=0
    ],
  };
  const shard3 = {
    labels: ['cat', 'rabbit'],
    matrix: [
      [1, 0], // cat:    cat=1, rabbit=0
      [0, 2], // rabbit: cat=0, rabbit=2
    ],
  };

  // The same data as one whole batch: expand every shard cell into the
  // corresponding label pairs and concatenate them in shard order.
  const expandedShards = [shard1, shard2, shard3].map(expandShardPairs);
  const allActual = expandedShards.flatMap((pairs) => pairs.actual);
  const allPredicted = expandedShards.flatMap((pairs) => pairs.predicted);

  it('merges partial, differently ordered shards into the batch matrix', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    accumulator.addShard(shard1);
    accumulator.addShard(shard2);
    accumulator.addShard(shard3);

    const merged = accumulator.toConfusionMatrix();
    const batch = ConfusionMatrix.fromLabels(allActual, allPredicted);

    // The natural first-seen registry order is exactly the batch's label
    // order for this feed sequence.
    expect(merged.getLabels()).toStrictEqual(['dog', 'cat', 'rabbit']);
    expect(merged.getMatrix()).toStrictEqual([
      [2, 1, 1],
      [0, 6, 0],
      [1, 0, 3],
    ]);
    expect(merged.getMatrix()).toStrictEqual(batch.getMatrix());
    expect(merged.getLabels()).toStrictEqual(batch.getLabels());
    expect(accumulator.getTotalCount()).toBe(14);
    expect(merged.getTotalCount()).toBe(batch.getTotalCount());
    expect(merged.getTotalCount()).toBe(14);
  });

  it('matches every cell count and every derived metric of whole-batch stats', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    accumulator.addShard(shard1).addShard(shard2).addShard(shard3);
    const merged = accumulator.toConfusionMatrix();
    const batch = ConfusionMatrix.fromLabels(allActual, allPredicted);

    for (const actual of batch.getLabels()) {
      for (const predicted of batch.getLabels()) {
        expect(merged.getCount(actual, predicted)).toBe(
          batch.getCount(actual, predicted),
        );
      }
    }
    expectAllMetricsMatch(merged, batch, batch.getLabels());
  });

  it('is independent of shard reception order and per-shard label permutation', () => {
    const orders: number[][] = [
      [0, 1, 2],
      [2, 1, 0],
      [1, 0, 2],
      [2, 0, 1],
      [0, 2, 1],
      [1, 2, 0],
    ];
    const shards = [shard1, shard2, shard3];
    const batch = ConfusionMatrix.fromLabels(allActual, allPredicted);
    const canonicalLabels = batch.getLabels();

    for (const order of orders) {
      const accumulator = new ConfusionMatrixAccumulator<string>();
      order.forEach((shardIndex, position) => {
        const shard = shards[shardIndex];
        // Permute the local class order of every shard with a fixed but
        // shard-specific permutation.
        const permutation =
          position % 2 === 0
            ? shard.labels.map((_, index) => index).reverse()
            : shard.labels.map((_, index) => index);
        accumulator.addShard(permuteShard(shard, permutation));
      });
      const merged = accumulator.toConfusionMatrix();
      for (const actual of canonicalLabels) {
        for (const predicted of canonicalLabels) {
          expect(merged.getCount(actual, predicted)).toBe(
            batch.getCount(actual, predicted),
          );
        }
      }
      expect(merged.getTotalCount()).toBe(14);
      expectAllMetricsMatch(merged, batch, canonicalLabels);
    }
  });

  it('is independent of shard size when feeding raw label pairs', () => {
    const batch = ConfusionMatrix.fromLabels(allActual, allPredicted);
    const chunkSizes = [1, 2, 3, 5, 7, 14];

    for (const size of chunkSizes) {
      const accumulator = new ConfusionMatrixAccumulator<string>();
      for (let start = 0; start < allActual.length; start += size) {
        const end = Math.min(start + size, allActual.length);
        accumulator.addLabels(
          allActual.slice(start, end),
          allPredicted.slice(start, end),
        );
      }
      const merged = accumulator.toConfusionMatrix();
      expect(merged.getTotalCount()).toBe(batch.getTotalCount());
      for (const actual of batch.getLabels()) {
        for (const predicted of batch.getLabels()) {
          expect(merged.getCount(actual, predicted)).toBe(
            batch.getCount(actual, predicted),
          );
        }
      }
      expectAllMetricsMatch(merged, batch, batch.getLabels());
    }
  });

  it('keeps memory bounded by the class set as shard and sample counts grow', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    const labels = ['cat', 'dog', 'rabbit'];
    let expectedTotal = 0;

    // 3000 shards, each a small matrix over the same fixed class set with
    // rotating subsets and orders. Retained state must stay a 3x3 matrix.
    for (let shard = 0; shard < 3000; shard++) {
      const subset = labels.filter((_, index) => (shard + index) % 2 === 0);
      const ordered = shard % 2 === 0 ? [...subset].reverse() : subset;
      const matrix = ordered.map((_, i) =>
        ordered.map((__, j) => (i === j ? 1 + ((shard + i + j) % 4) : 0)),
      );
      accumulator.addShard({ matrix, labels: ordered });
      expectedTotal += matrix.flat().reduce((sum, value) => sum + value, 0);
    }

    expect(accumulator.getClassCount()).toBe(3);
    expect(accumulator.getLabels()).toHaveLength(3);
    const matrix = accumulator.getMatrix();
    expect(matrix).toHaveLength(3);
    expect(matrix.every((row) => Array.isArray(row) && row.length === 3)).toBe(
      true,
    );
    expect(accumulator.getTotalCount()).toBe(expectedTotal);
    expect(accumulator.getTotalCount()).toBeGreaterThan(3000);
  });

  it('continues to apply strict equality label comparison', () => {
    const strictShards: Array<{ matrix: number[][]; labels: Label[] }> = [
      { labels: [1], matrix: [[2]] },
      { labels: ['1'], matrix: [[3]] },
      { labels: [true], matrix: [[4]] },
      { labels: [0], matrix: [[7]] },
      { labels: [false], matrix: [[8]] },
      {
        labels: [1, '1'],
        matrix: [
          [0, 5],
          [6, 0],
        ],
      },
    ];
    const accumulator = new ConfusionMatrixAccumulator<Label>();
    for (const shard of strictShards) {
      accumulator.addShard(shard);
    }

    expect(accumulator.getClassCount()).toBe(5);
    expect(accumulator.getCount(1, 1)).toBe(2);
    expect(accumulator.getCount('1', '1')).toBe(3);
    expect(accumulator.getCount(true, true)).toBe(4);
    expect(accumulator.getCount(0, 0)).toBe(7);
    expect(accumulator.getCount(false, false)).toBe(8);
    expect(accumulator.getCount(1, '1')).toBe(5);
    expect(accumulator.getCount('1', 1)).toBe(6);

    const pairs = strictShards.map(expandShardPairs);
    const batch = ConfusionMatrix.fromLabels(
      pairs.flatMap((p) => p.actual),
      pairs.flatMap((p) => p.predicted),
    );
    const merged = accumulator.toConfusionMatrix();
    for (const actual of batch.getLabels()) {
      for (const predicted of batch.getLabels()) {
        expect(merged.getCount(actual, predicted)).toBe(
          batch.getCount(actual, predicted),
        );
      }
    }
  });

  it('honours a fixed labels list and ignores unknown classes like fromLabels', () => {
    const shard = {
      labels: ['A', 'B', 'C'],
      matrix: [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
      ],
    };
    const accumulator = new ConfusionMatrixAccumulator<string>({
      labels: ['A', 'B'],
    });
    accumulator.addShard(shard);

    expect(accumulator.getLabels()).toStrictEqual(['A', 'B']);
    expect(accumulator.getMatrix()).toStrictEqual([
      [1, 2],
      [4, 5],
    ]);

    const pairs = expandShardPairs(shard);
    const batch = ConfusionMatrix.fromLabels(pairs.actual, pairs.predicted, {
      labels: ['A', 'B'],
    });
    const merged = accumulator.toConfusionMatrix();
    expect(merged.getLabels()).toStrictEqual(batch.getLabels());
    expect(merged.getMatrix()).toStrictEqual(batch.getMatrix());
  });

  it('applies the sort option to the produced matrix like fromLabels', () => {
    const comparator = (a: Label, b: Label) => (a as number) - (b as number);
    const accumulator = new ConfusionMatrixAccumulator<number>({
      sort: comparator,
    });
    accumulator.addShard({
      labels: [3, 1],
      matrix: [
        [1, 0],
        [0, 1],
      ],
    });
    accumulator.addShard({
      labels: [2, 1],
      matrix: [
        [1, 1],
        [0, 0],
      ],
    });

    const batch = ConfusionMatrix.fromLabels([3, 1, 2, 2], [3, 1, 2, 1], {
      sort: comparator,
    });
    const merged = accumulator.toConfusionMatrix();
    expect(merged.getLabels()).toStrictEqual([1, 2, 3]);
    expect(merged.getLabels()).toStrictEqual(batch.getLabels());
    expect(merged.getMatrix()).toStrictEqual(batch.getMatrix());
  });

  it('accepts ConfusionMatrix instances, raw pairs, accumulators and static helpers', () => {
    const matrixShard = ConfusionMatrix.fromLabels(
      ['cat', 'dog'],
      ['dog', 'dog'],
    );
    const accumulator = new ConfusionMatrixAccumulator<string>();
    accumulator.addShard(matrixShard);
    accumulator.add({ actual: ['rabbit'], predicted: ['rabbit'] });
    accumulator.addLabels(['cat'], ['cat']);

    const other = new ConfusionMatrixAccumulator<string>();
    other.addShard({ labels: ['dog'], matrix: [[4]] });
    accumulator.merge(other);

    const viaStatic = ConfusionMatrix.fromShards([
      { matrix: [[1]], labels: ['cat'] },
      matrixShard,
      { actual: ['rabbit'], predicted: ['rabbit'] },
    ]);
    const viaAggregate = aggregateShards([
      { matrix: [[1]], labels: ['cat'] },
      { matrix: [[2]], labels: ['dog'] },
    ]);
    const viaMergeFn = mergeConfusionMatrices([
      new ConfusionMatrix([[1]], ['cat']),
      { matrix: [[2]], labels: ['dog'] },
    ]);

    expect(accumulator.toConfusionMatrix().getTotalCount()).toBe(2 + 1 + 1 + 4);
    expect(viaStatic.getTotalCount()).toBe(1 + 2 + 1);
    expect(viaAggregate.getCount('cat', 'cat')).toBe(1);
    expect(viaAggregate.getCount('dog', 'dog')).toBe(2);
    expect(viaMergeFn.getCount('cat', 'cat')).toBe(1);
    expect(viaMergeFn.getCount('dog', 'dog')).toBe(2);

    expect(ConfusionMatrixAggregator).toBe(ConfusionMatrixAccumulator);
    expect(StreamingConfusionMatrix).toBe(ConfusionMatrixAccumulator);
    const aliasInstance = new ConfusionMatrixAggregator<string>();
    aliasInstance.addShard({ labels: ['x'], matrix: [[9]] });
    expect(aliasInstance.build().getCount('x', 'x')).toBe(9);
    expect(aliasInstance.getConfusionMatrix().getTotalCount()).toBe(9);

    const streamInstance = new StreamingConfusionMatrix<string>();
    streamInstance.push({ labels: ['y'], matrix: [[3]] });
    expect(streamInstance.toConfusionMatrix().getCount('y', 'y')).toBe(3);
  });

  it('supports positional labels and direct two-array add/update/addBatch calls', () => {
    // Positional labels array is shorthand for { labels }.
    const fixed = new ConfusionMatrixAccumulator<string>(['a', 'b']);
    fixed.addShard({
      labels: ['a', 'b', 'c'],
      matrix: [
        [1, 2, 9],
        [3, 4, 9],
        [9, 9, 9],
      ],
    });
    expect(fixed.getLabels()).toStrictEqual(['a', 'b']);
    expect(fixed.getMatrix()).toStrictEqual([
      [1, 2],
      [3, 4],
    ]);

    // add(actual, predicted) two-argument form.
    const direct = new ConfusionMatrixAccumulator<string>();
    direct.add(['x', 'y', 'x'], ['x', 'y', 'y']);
    expect(direct.toConfusionMatrix().getMatrix()).toStrictEqual([
      [1, 1],
      [0, 1],
    ]);

    // update() accepts any shard input; addBatch() mirrors addLabels().
    direct.update({ labels: ['x'], matrix: [[2]] });
    direct.addBatch(['y'], ['x']);
    expect(direct.getCount('x', 'x')).toBe(3);
    expect(direct.getCount('x', 'y')).toBe(1);
    expect(direct.getCount('y', 'y')).toBe(1);
    expect(direct.getCount('y', 'x')).toBe(1);
    expect(direct.getTotalCount()).toBe(6);
  });

  it('returns independent snapshots and supports chaining', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    const first = accumulator
      .addShard({ labels: ['a'], matrix: [[1]] })
      .addLabels(['b'], ['b'])
      .toConfusionMatrix();
    expect(first.getTotalCount()).toBe(2);

    accumulator.addShard({
      labels: ['a', 'b'],
      matrix: [
        [1, 0],
        [0, 1],
      ],
    });
    expect(first.getTotalCount()).toBe(2);
    expect(first.getCount('a', 'a')).toBe(1);

    const second = accumulator.toConfusionMatrix();
    expect(second.getTotalCount()).toBe(4);
    expect(accumulator.getTotalCount()).toBe(4);
  });

  it('throws on invalid shards and unknown labels', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    expect(() => accumulator.addLabels(['a', 'b'], ['a'])).toThrow(
      /must have the same length/,
    );
    expect(() =>
      accumulator.addShard({ labels: ['a', 'b'], matrix: [[1, 2]] }),
    ).toThrow(/same length/);
    // Square check: matching axis length but a ragged row.
    expect(() =>
      accumulator.addShard({
        labels: ['a', 'b'],
        matrix: [[1, 2], [3]],
      }),
    ).toThrow(/must be square/);
    // Non-array row.
    expect(() =>
      accumulator.addShard({
        labels: ['a', 'b'],
        matrix: [[1, 2], 'not-a-row'] as unknown as number[][],
      }),
    ).toThrow(/must be square/);
    // Missing matrix/labels payload.
    expect(() =>
      accumulator.addShard({} as unknown as ConfusionMatrixShard<string>),
    ).toThrow(/matrix and a labels array/);
    expect(() => accumulator.getCount('nope', 'a')).toThrow(
      /label does not exist/,
    );
  });

  it('reproduces the wikipedia example after sharding and reordering', () => {
    const wikipedia = new ConfusionMatrix(
      [
        [5, 3, 0],
        [2, 3, 1],
        [0, 2, 11],
      ],
      ['cat', 'dog', 'rabbit'],
    );
    const pairs = expandPairs(wikipedia);

    // Split the expanded pairs into four shards with arbitrary cuts and turn
    // each into its own matrix with a permuted local label order.
    const cuts = [0, 7, 15, 21, pairs.actual.length];
    const accumulator = new ConfusionMatrixAccumulator<string>();
    for (let s = 0; s < cuts.length - 1; s++) {
      const actualSlice = pairs.actual.slice(cuts[s], cuts[s + 1]);
      const predictedSlice = pairs.predicted.slice(cuts[s], cuts[s + 1]);
      const shardCm = ConfusionMatrix.fromLabels(actualSlice, predictedSlice);
      const labels = shardCm.getLabels();
      const permutation =
        s % 2 === 0
          ? labels.map((_, i) => i).reverse()
          : labels.map((_, i) => i);
      accumulator.addShard(
        permuteShard({ matrix: shardCm.getMatrix(), labels }, permutation),
      );
    }

    const merged = accumulator.toConfusionMatrix();
    expect(merged.getTotalCount()).toBe(27);
    expect(merged.getTrueCount()).toBe(19);
    expect(merged.getTruePositiveCount('cat')).toBe(5);
    expect(merged.getFalseNegativeCount('cat')).toBe(3);
    expect(merged.getFalsePositiveCount('cat')).toBe(2);
    expect(merged.getTrueNegativeCount('cat')).toBe(17);
    expect(merged.getConfusionTable('cat')).toStrictEqual([
      [5, 3],
      [2, 17],
    ]);
    expect(merged.getAccuracy()).toBe(19 / 27);
    expectAllMetricsMatch(merged, wikipedia, wikipedia.getLabels());
  });

  it('randomized property test: arbitrary sharding, ordering and feeding style', () => {
    const rand = mulberry32(20261209);
    const pool = ['cat', 'dog', 'rabbit', 'mouse', 'fox'];

    for (let trial = 0; trial < 40; trial++) {
      const labelCount = 2 + Math.floor(rand() * (pool.length - 1));
      const labels = pool.slice(0, labelCount);
      const sampleCount = 20 + Math.floor(rand() * 220);
      const allActual: string[] = [];
      const allPredicted: string[] = [];
      for (let i = 0; i < sampleCount; i++) {
        allActual.push(labels[Math.floor(rand() * labelCount)]);
        allPredicted.push(labels[Math.floor(rand() * labelCount)]);
      }
      const batch = ConfusionMatrix.fromLabels(allActual, allPredicted);

      // Random contiguous cuts -> random shard sizes.
      const cuts = [0];
      let position = 0;
      while (position < sampleCount) {
        position += 1 + Math.floor(rand() * 25);
        cuts.push(Math.min(position, sampleCount));
      }
      if (cuts[cuts.length - 1] !== sampleCount) cuts.push(sampleCount);

      const accumulator = new ConfusionMatrixAccumulator<string>();
      const shardOrder = cuts.slice(0, -1).map((_, i) => i);
      // Randomize reception order of the shards.
      for (let i = shardOrder.length - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [shardOrder[i], shardOrder[j]] = [shardOrder[j], shardOrder[i]];
      }

      for (const shardIndex of shardOrder) {
        const start = cuts[shardIndex];
        const end = cuts[shardIndex + 1];
        if (start === end) continue;
        const style = Math.floor(rand() * 3);
        if (style === 0) {
          // Feed raw pairs directly.
          accumulator.addLabels(
            allActual.slice(start, end),
            allPredicted.slice(start, end),
          );
        } else {
          // Reduce to a shard matrix, permute its local label order, merge.
          const shardCm = ConfusionMatrix.fromLabels(
            allActual.slice(start, end),
            allPredicted.slice(start, end),
          );
          const shardLabels = shardCm.getLabels();
          const permutation = shardLabels.map((_, i) => i);
          for (let i = permutation.length - 1; i > 0; i--) {
            const j = Math.floor(rand() * (i + 1));
            [permutation[i], permutation[j]] = [permutation[j], permutation[i]];
          }
          const shard = permuteShard(
            { matrix: shardCm.getMatrix(), labels: shardLabels },
            permutation,
          );
          if (style === 1) {
            accumulator.addShard(shard);
          } else {
            accumulator.add(shard);
          }
        }
      }

      const merged = accumulator.toConfusionMatrix();
      expect(merged.getTotalCount()).toBe(sampleCount);
      for (const actual of batch.getLabels()) {
        for (const predicted of batch.getLabels()) {
          expect(merged.getCount(actual, predicted)).toBe(
            batch.getCount(actual, predicted),
          );
        }
      }
      expectAllMetricsMatch(merged, batch, batch.getLabels());

      // A second accumulator receiving the same shards in yet another order
      // must agree label-keyed, and sorted output must be array-identical.
      const stringCompare = (a: Label, b: Label) =>
        String(a).localeCompare(String(b));
      const sorted = new ConfusionMatrixAccumulator<string>({
        sort: stringCompare,
      });
      for (let i = cuts.length - 2; i >= 0; i--) {
        const start = cuts[i];
        const end = cuts[i + 1];
        if (start === end) continue;
        sorted.addLabels(
          allActual.slice(start, end),
          allPredicted.slice(start, end),
        );
      }
      const sortedBatch = ConfusionMatrix.fromLabels(allActual, allPredicted, {
        sort: stringCompare,
      });
      expect(sorted.toConfusionMatrix().getLabels()).toStrictEqual(
        sortedBatch.getLabels(),
      );
      expect(sorted.toConfusionMatrix().getMatrix()).toStrictEqual(
        sortedBatch.getMatrix(),
      );
    }
  });

  it('supports an empty accumulator and empty shards', () => {
    const accumulator = new ConfusionMatrixAccumulator<string>();
    expect(accumulator.getClassCount()).toBe(0);
    expect(accumulator.getLabels()).toStrictEqual([]);
    expect(accumulator.getMatrix()).toStrictEqual([]);
    expect(accumulator.getTotalCount()).toBe(0);

    accumulator.addLabels([], []);
    expect(accumulator.getClassCount()).toBe(0);
    expect(accumulator.getTotalCount()).toBe(0);

    const cm = accumulator.toConfusionMatrix();
    expect(cm.getLabels()).toStrictEqual([]);
    expect(cm.getMatrix()).toStrictEqual([]);
    expect(cm.getTotalCount()).toBe(0);
  });
});
