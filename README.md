# confusion-matrix

[![NPM version][npm-image]][npm-url]
[![build status][ci-image]][ci-url]
[![npm download][download-image]][download-url]

Confusion matrix for supervised classification. Compute metrics on your classification like accuracy, sensitivity, specificity. The list of implemented metrics were inspired from [the confusion matrix wikipedia page](https://en.wikipedia.org/wiki/Confusion_matrix). See [API documentation](https://mljs.github.io/confusion-matrix/) for the list of metrics.

## Installation

`$ npm install --save ml-confusion-matrix`

## Usage

### Load the library

```js
// CommonJS
const { ConfusionMatrix } = require('ml-confusion-matrix');

// ES6 module syntax
import { ConfusionMatrix } from 'ml-confusion-matrix';
```

### Instanciate from the list of true and predicted labels

Handy if you want a confusion matrix from a cross-validation or from the test data set prediction results.

```js
const trueLabels = [0, 1, 0, 1, 1, 0];
const predictedLabels = [1, 1, 1, 1, 0, 0];

// The order of the arguments are important !!!
const CM2 = ConfusionMatrix.fromLabels(trueLabels, predictedLabels);
console.log(CM2.getAccuracy()); // 0.5
```

### Instanciate from confusion matrix

You can call the constructor directly with the confusion matrix and the labels corresponding to each rows/columns.

```js
const CM1 = new ConfusionMatrix(
  [
    [13, 2],
    [10, 5],
  ],
  ['cat', 'dog'],
);
console.log(CM1.getTruePositiveCount('cat')); // 13
```

### Aggregate sharded or streaming classification results

When classification inference is run in batches, each shard may only contain a
subset of the classes and may list them in a different order. Use
`ConfusionMatrixAccumulator` to continuously merge these shard statistics into
one confusion matrix. The accumulator keeps only the `K x K` count matrix and
the `K` labels (where `K` is the number of distinct classes), so its memory
usage does not grow with the number of processed shards or historical samples.

Labels are matched with the strict equality operator (`===`), the same
comparison rule as `ConfusionMatrix.fromLabels`. Merging is additive and
order-independent: shard size and reception order do not affect the result,
and every cell count, the total sample count and all derived metrics are
identical to statistics computed directly on the whole batch.

```js
const { ConfusionMatrixAccumulator } = require('ml-confusion-matrix');

const accumulator = new ConfusionMatrixAccumulator();

// A shard can be a confusion matrix with its own local, possibly partial and
// differently ordered label list. Rows are actual labels, columns predicted.
accumulator.addShard({
  labels: ['cat', 'dog'],
  matrix: [
    [13, 2],
    [10, 5],
  ],
});

// Shards can also be fed as raw actual/predicted label pairs...
accumulator.addLabels(['cat', 'dog', 'rabbit'], ['cat', 'dog', 'cat']);

// ...or as ConfusionMatrix instances, plain shards, or other accumulators.
accumulator.addShard(new ConfusionMatrix([[1]], ['rabbit']));

// Take a snapshot at any time; further additions do not change it.
const CM = accumulator.toConfusionMatrix();
console.log(CM.getTotalCount());
console.log(CM.getAccuracy());
```

If the complete class set is known in advance, pass `{ labels }` (and optionally
`{ sort }`) to fix the canonical order and ignore labels outside the set, with
the same semantics as `ConfusionMatrix.fromLabels`:

```js
const accumulator = new ConfusionMatrixAccumulator({
  labels: ['cat', 'dog', 'rabbit'],
  sort: (a, b) => a.localeCompare(b),
});
```

For a one-shot merge of an iterable of shards, use the static helper (also
available as the standalone `aggregateShards` / `mergeConfusionMatrices`
functions and as the `ConfusionMatrixAggregator` / `StreamingConfusionMatrix`
aliases):

```js
const CM = ConfusionMatrix.fromShards(shards);
```

## License

[MIT](./LICENSE)

[npm-image]: https://img.shields.io/npm/v/ml-confusion-matrix.svg?style=flat-square
[npm-url]: https://npmjs.org/package/ml-confusion-matrix
[ci-image]: https://github.com/mljs/confusion-matrix/workflows/Node.js%20CI/badge.svg?branch=main
[ci-url]: https://github.com/mljs/confusion-matrix/actions?query=workflow%3A%22Node.js+CI%22
[download-image]: https://img.shields.io/npm/dm/ml-confusion-matrix.svg?style=flat-square
[download-url]: https://npmjs.org/package/ml-confusion-matrix
