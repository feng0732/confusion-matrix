/**
 * Constructs a confusion matrix
 * @class ConfusionMatrix
 * @example
 * const CM = new ConfusionMatrix([[13, 2], [10, 5]], ['cat', 'dog'])
 * @param matrix - The confusion matrix, a 2D Array. Rows represent the actual label and columns the predicted label.
 * @param labels - Labels of the confusion matrix, a 1D Array
 */
export class ConfusionMatrix<T extends Label> {
  private labels: T[];
  private matrix: number[][];
  constructor(matrix: number[][], labels: T[]) {
    if (matrix.length > 0 && matrix.length !== matrix[0].length) {
      throw new Error('Confusion matrix must be square');
    }
    if (labels.length !== matrix.length) {
      throw new Error(
        'Confusion matrix and labels should have the same length',
      );
    }
    this.labels = labels;
    this.matrix = matrix;
  }

  /**
   * Construct confusion matrix from the predicted and actual labels (classes). Be sure to provide the arguments in
   * the correct order!
   * @param actual  - The predicted labels of the classification
   * @param predicted - The actual labels of the classification. Has to be of same length as predicted.
   * @param [options] - Additional options
   * @param [options.labels] - The list of labels that should be used. If not provided the distinct set
   *     of labels present in predicted and actual is used. Labels are compared using the strict equality operator
   *     '==='
   * @param [options.sort]
   * @return Confusion matrix
   */
  static fromLabels<T extends Label>(
    actual: T[],
    predicted: T[],
    options: FromLabelsOptions<T> = {},
  ) {
    if (predicted.length !== actual.length) {
      throw new Error('predicted and actual must have the same length');
    }
    let distinctLabels: Set<T>;
    if (options.labels) {
      distinctLabels = new Set(options.labels);
    } else {
      distinctLabels = new Set([...actual, ...predicted]);
    }
    const labels = Array.from(distinctLabels);
    if (options.sort) {
      labels.sort(options.sort);
    }

    // Create confusion matrix and fill with 0's
    const matrix: number[][] = Array.from({ length: labels.length });
    for (let i = 0; i < matrix.length; i++) {
      matrix[i] = new Array(matrix.length);
      matrix[i].fill(0);
    }

    for (let i = 0; i < predicted.length; i++) {
      const actualIdx = labels.indexOf(actual[i]);
      const predictedIdx = labels.indexOf(predicted[i]);
      if (actualIdx >= 0 && predictedIdx >= 0) {
        matrix[actualIdx][predictedIdx]++;
      }
    }

    return new ConfusionMatrix(matrix, labels);
  }

  /**
   * Aggregate classification statistics received as shards (partial confusion
   * matrices with their own, possibly differently ordered, label lists, or raw
   * `actual`/`predicted` label pairs) into a single confusion matrix.
   *
   * Shards are merged by matching labels with the strict equality operator
   * (`===`), so the result does not depend on shard size or reception order.
   * This is a one-shot convenience wrapper around
   * {@link ConfusionMatrixAccumulator}; use the accumulator directly when
   * shards arrive continuously.
   * @param shards - Iterable of shard results
   * @param [options] - Same options as {@link ConfusionMatrixAccumulator}
   * @return The consolidated confusion matrix
   * @example
   * const cm = ConfusionMatrix.fromShards([
   *   { matrix: [[1, 0], [0, 1]], labels: ['cat', 'dog'] },
   *   { matrix: [[1, 0], [0, 0]], labels: ['rabbit', 'cat'] },
   * ]);
   */
  static fromShards<T extends Label>(
    shards: Iterable<ShardInput<T>>,
    options: ConfusionMatrixAccumulatorOptions<T> = {},
  ): ConfusionMatrix<T> {
    const accumulator = new ConfusionMatrixAccumulator<T>(options);
    for (const shard of shards) {
      accumulator.add(shard);
    }
    return accumulator.toConfusionMatrix();
  }

  /**
   * Get the confusion matrix
   */
  getMatrix() {
    return this.matrix;
  }

  getLabels() {
    return this.labels;
  }

  /**
   * Get the total number of samples
   */
  getTotalCount() {
    let predicted = 0;
    for (const row of this.matrix) {
      for (const element of row) {
        predicted += element;
      }
    }
    return predicted;
  }

  /**
   * Get the total number of true predictions
   */
  getTrueCount() {
    let count = 0;
    for (let i = 0; i < this.matrix.length; i++) {
      count += this.matrix[i][i];
    }
    return count;
  }

  /**
   * Get the total number of false predictions.
   */
  getFalseCount() {
    return this.getTotalCount() - this.getTrueCount();
  }

  /**
   * Get the number of true positive predictions.
   * @param label - The label that should be considered "positive"
   */
  getTruePositiveCount(label: T): number {
    const index = this.getIndex(label);
    return this.matrix[index][index];
  }

  /**
   * Get the number of true negative predictions.
   * @param label - The label that should be considered "positive"
   */
  getTrueNegativeCount(label: T) {
    const index = this.getIndex(label);
    let count = 0;
    for (let i = 0; i < this.matrix.length; i++) {
      for (let j = 0; j < this.matrix.length; j++) {
        if (i !== index && j !== index) {
          count += this.matrix[i][j];
        }
      }
    }
    return count;
  }

  /**
   * Get the number of false positive predictions.
   * @param label - The label that should be considered "positive"
   */
  getFalsePositiveCount(label: T) {
    const index = this.getIndex(label);
    let count = 0;
    for (let i = 0; i < this.matrix.length; i++) {
      if (i !== index) {
        count += this.matrix[i][index];
      }
    }
    return count;
  }

  /**
   * Get the number of false negative predictions.
   * @param label - The label that should be considered "positive"
   */
  getFalseNegativeCount(label: T): number {
    const index = this.getIndex(label);
    let count = 0;
    for (let i = 0; i < this.matrix.length; i++) {
      if (i !== index) {
        count += this.matrix[index][i];
      }
    }
    return count;
  }

  /**
   * Get the number of real positive samples.
   * @param label - The label that should be considered "positive"
   */
  getPositiveCount(label: T) {
    return this.getTruePositiveCount(label) + this.getFalseNegativeCount(label);
  }

  /**
   * Get the number of real negative samples.
   * @param  label - The label that should be considered "positive"
   */
  getNegativeCount(label: T) {
    return this.getTrueNegativeCount(label) + this.getFalsePositiveCount(label);
  }

  /**
   * Get the index in the confusion matrix that corresponds to the given label
   * @param label - The label to search for
   * @throws if the label is not found
   */
  getIndex(label: T): number {
    const index = this.labels.indexOf(label);
    if (index === -1) throw new Error('The label does not exist');
    return index;
  }

  /**
   * Get the true positive rate a.k.a. sensitivity. Computes the ratio between the number of true positive predictions and the total number of positive samples.
   * {@link https://en.wikipedia.org/wiki/Sensitivity_and_specificity}
   * @param label - The label that should be considered "positive"
   * @return The true positive rate [0-1]
   */
  getTruePositiveRate(label: T) {
    return this.getTruePositiveCount(label) / this.getPositiveCount(label);
  }

  /**
   * Get the true negative rate a.k.a. specificity. Computes the ration between the number of true negative predictions and the total number of negative samples.
   * {@link https://en.wikipedia.org/wiki/Sensitivity_and_specificity}
   * @param label - The label that should be considered "positive"
   * @return The true negative rate a.k.a. specificity.
   */
  getTrueNegativeRate(label: T) {
    return this.getTrueNegativeCount(label) / this.getNegativeCount(label);
  }

  /**
   * Get the positive predictive value a.k.a. precision. Computes TP / (TP + FP)
   * {@link https://en.wikipedia.org/wiki/Positive_and_negative_predictive_values}
   * @param label - The label that should be considered "positive"
   * @return the positive predictive value a.k.a. precision.
   */
  getPositivePredictiveValue(label: T) {
    const TP = this.getTruePositiveCount(label);
    return TP / (TP + this.getFalsePositiveCount(label));
  }

  /**
   * Negative predictive value
   * {@link https://en.wikipedia.org/wiki/Positive_and_negative_predictive_values}
   * @param label - The label that should be considered "positive"
   */
  getNegativePredictiveValue(label: T) {
    const TN = this.getTrueNegativeCount(label);
    return TN / (TN + this.getFalseNegativeCount(label));
  }

  /**
   * False negative rate a.k.a. miss rate.
   * {@link https://en.wikipedia.org/wiki/Type_I_and_type_II_errors#False_positive_and_false_negative_rates}
   * @param label - The label that should be considered "positive"
   */
  getFalseNegativeRate(label: T) {
    return 1 - this.getTruePositiveRate(label);
  }

  /**
   * False positive rate a.k.a. fall-out rate.
   * {@link https://en.wikipedia.org/wiki/Type_I_and_type_II_errors#False_positive_and_false_negative_rates}
   * @param  label - The label that should be considered "positive"
   */
  getFalsePositiveRate(label: T) {
    return 1 - this.getTrueNegativeRate(label);
  }

  /**
   * False discovery rate (FDR)
   * {@link https://en.wikipedia.org/wiki/False_discovery_rate}
   * @param label - The label that should be considered "positive"
   */
  getFalseDiscoveryRate(label: T) {
    const FP = this.getFalsePositiveCount(label);
    return FP / (FP + this.getTruePositiveCount(label));
  }

  /**
   * False omission rate (FOR)
   * @param label - The label that should be considered "positive"
   */
  getFalseOmissionRate(label: T) {
    const FN = this.getFalseNegativeCount(label);
    return FN / (FN + this.getTruePositiveCount(label));
  }

  /**
   * F1 score
   * {@link https://en.wikipedia.org/wiki/F1_score}
   * @param label - The label that should be considered "positive"
   */
  getF1Score(label: T) {
    const TP = this.getTruePositiveCount(label);
    return (
      (2 * TP) /
      (2 * TP +
        this.getFalsePositiveCount(label) +
        this.getFalseNegativeCount(label))
    );
  }

  /**
   * Matthews correlation coefficient (MCC)
   * {@link https://en.wikipedia.org/wiki/Matthews_correlation_coefficient}
   * @param label - The label that should be considered "positive"
   */
  getMatthewsCorrelationCoefficient(label: T) {
    const TP = this.getTruePositiveCount(label);
    const TN = this.getTrueNegativeCount(label);
    const FP = this.getFalsePositiveCount(label);
    const FN = this.getFalseNegativeCount(label);
    return (
      (TP * TN - FP * FN) /
      Math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    );
  }

  /**
   * Informedness
   * {@link https://en.wikipedia.org/wiki/Youden%27s_J_statistic}
   * @param label - The label that should be considered "positive"
   */
  getInformedness(label: T) {
    return (
      this.getTruePositiveRate(label) + this.getTrueNegativeRate(label) - 1
    );
  }

  /**
   * Markedness
   * @param label - The label that should be considered "positive"
   */
  getMarkedness(label: T) {
    return (
      this.getPositivePredictiveValue(label) +
      this.getNegativePredictiveValue(label) -
      1
    );
  }

  /**
   * Get the confusion table.
   * @param label - The label that should be considered "positive"
   * @return The 2x2 confusion table. [[TP, FN], [FP, TN]]
   */
  getConfusionTable(label: T) {
    return [
      [this.getTruePositiveCount(label), this.getFalseNegativeCount(label)],
      [this.getFalsePositiveCount(label), this.getTrueNegativeCount(label)],
    ];
  }

  /**
   * Get total accuracy.
   * The ratio between the number of true predictions and total number of classifications ([0-1])
   */
  getAccuracy() {
    let correct = 0;
    let incorrect = 0;
    for (let i = 0; i < this.matrix.length; i++) {
      for (let j = 0; j < this.matrix.length; j++) {
        if (i === j) correct += this.matrix[i][j];
        else incorrect += this.matrix[i][j];
      }
    }
    return correct / (correct + incorrect);
  }

  /**
   * Returns the element in the confusion matrix that corresponds to the given actual and predicted labels.
   * @param actual - The true label
   * @param predicted - The predicted label
   * @return The element in the confusion matrix
   */
  getCount(actual: T, predicted: T) {
    const actualIndex = this.getIndex(actual);
    const predictedIndex = this.getIndex(predicted);
    return this.matrix[actualIndex][predictedIndex];
  }

  /**
   * Compute the general prediction accuracy
   * @deprecated Use getAccuracy
   * @return The prediction accuracy ([0-1]
   */
  get accuracy() {
    return this.getAccuracy();
  }

  /**
   * Compute the number of predicted observations
   * @deprecated Use getTotalCount
   */
  get total() {
    return this.getTotalCount();
  }
}

export type Label = boolean | number | string;

interface FromLabelsOptions<T extends Label> {
  labels?: T[];
  sort?: (...args: Label[]) => number;
}

/**
 * A shard of classification statistics already reduced to a confusion matrix.
 * Rows represent the actual labels and columns the predicted labels, aligned
 * with {@link ConfusionMatrixShard.labels}. The label list only needs to
 * contain the classes that occur in this shard and its order may differ from
 * the other shards.
 */
export interface ConfusionMatrixShard<T extends Label = Label> {
  matrix: number[][];
  labels: T[];
}

/**
 * A shard described by the raw predicted and actual label pairs.
 */
export interface ShardLabelPair<T extends Label = Label> {
  actual: T[];
  predicted: T[];
}

/**
 * Any accepted shard input: a {@link ConfusionMatrix} instance, a plain
 * `{ matrix, labels }` shard, another {@link ConfusionMatrixAccumulator}, or
 * raw `{ actual, predicted }` label pairs.
 */
export type ShardInput<T extends Label = Label> =
  | ConfusionMatrix<T>
  | ConfusionMatrixShard<T>
  | ConfusionMatrixAccumulator<T>
  | ShardLabelPair<T>;

/**
 * Options for {@link ConfusionMatrixAccumulator}.
 */
export interface ConfusionMatrixAccumulatorOptions<T extends Label = Label> {
  /**
   * The complete list of classes. When provided the accumulator is fixed to
   * these labels (in the given order, de-duplicated) and counts involving any
   * other label are ignored, matching the behaviour of
   * {@link ConfusionMatrix.fromLabels} with `options.labels`. When omitted,
   * the class set is discovered dynamically from the received shards.
   */
  labels?: T[];
  /**
   * Optional comparator used to order the labels of the produced matrix, with
   * the same semantics as the `sort` option of
   * {@link ConfusionMatrix.fromLabels}.
   */
  sort?: (a: Label, b: Label) => number;
}

/**
 * Continuously aggregates shard-wise confusion statistics.
 *
 * Each shard may only contain a subset of the classes and may list them in a
 * different order. The accumulator keeps a single dense count matrix aligned
 * to a canonical label registry: merging a shard only adds its cells after
 * mapping its labels through the strict equality operator (`===`), the same
 * comparison rule used by {@link ConfusionMatrix.fromLabels}.
 *
 * Because only the `K x K` count matrix and the `K` labels are retained
 * (where `K` is the number of distinct classes), memory usage stays bounded by
 * the class set and does not grow with the number of processed shards or the
 * number of historical samples. The merged counts are independent of shard
 * sizes and reception order.
 *
 * @example
 * const accumulator = new ConfusionMatrixAccumulator();
 * accumulator.addShard({ matrix: [[1, 0], [0, 1]], labels: ['cat', 'dog'] });
 * accumulator.addLabels(['dog', 'cat'], ['cat', 'cat']);
 * const cm = accumulator.toConfusionMatrix();
 */
export class ConfusionMatrixAccumulator<T extends Label = Label> {
  private readonly fixedLabels: boolean;
  private readonly sortComparator?: (a: Label, b: Label) => number;
  private labels: T[];
  private matrix: number[][];

  constructor(options: ConfusionMatrixAccumulatorOptions<T> | T[] = {}) {
    // Convenience shorthand: `new ConfusionMatrixAccumulator(['a', 'b'])`
    // is equivalent to `new ConfusionMatrixAccumulator({ labels: [...] })`.
    const resolvedOptions: ConfusionMatrixAccumulatorOptions<T> = Array.isArray(
      options,
    )
      ? { labels: options }
      : options;
    this.sortComparator = resolvedOptions.sort;
    if (resolvedOptions.labels !== undefined) {
      // Mirror ConfusionMatrix.fromLabels: de-duplicate while preserving order.
      this.labels = Array.from(new Set(resolvedOptions.labels));
      this.fixedLabels = true;
      this.matrix = createZeroMatrix(this.labels.length);
    } else {
      this.labels = [];
      this.matrix = [];
      this.fixedLabels = false;
    }
  }

  /**
   * Add a shard given as an aligned confusion matrix and its local labels.
   * Accepts a plain `{ matrix, labels }` object or a {@link ConfusionMatrix}
   * instance. Labels are matched with strict equality, so the shard's own
   * label order and its subset of classes do not matter.
   * @param shard - The shard statistics to merge
   * @return This accumulator, for chaining
   */
  addShard(
    shard: ConfusionMatrix<T> | ConfusionMatrixShard<T>,
  ): ConfusionMatrixAccumulator<T> {
    const { matrix, labels } = readMatrixShard(shard);
    if (!Array.isArray(matrix) || !Array.isArray(labels)) {
      throw new Error('A shard must provide a matrix and a labels array');
    }
    if (matrix.length !== labels.length) {
      throw new Error(
        'Confusion matrix and labels should have the same length',
      );
    }
    for (const row of matrix) {
      if (!Array.isArray(row) || row.length !== labels.length) {
        throw new Error('Shard confusion matrix must be square');
      }
    }

    // Resolve every axis label first so that even all-zero rows/columns of a
    // shard contribute their declared classes to the global registry.
    const actualIndices = labels.map((label) => this.resolveLabel(label));
    const predictedIndices = labels.map((label) => this.resolveLabel(label));

    for (let i = 0; i < matrix.length; i++) {
      const actualIndex = actualIndices[i];
      if (actualIndex === -1) {
        continue;
      }
      const row = matrix[i];
      for (let j = 0; j < row.length; j++) {
        const value = row[j];
        if (value === 0) {
          continue;
        }
        const predictedIndex = predictedIndices[j];
        if (predictedIndex === -1) {
          continue;
        }
        this.matrix[actualIndex][predictedIndex] += value;
      }
    }
    return this;
  }

  /**
   * Add a shard of raw actual and predicted label pairs. The pairs are first
   * reduced with the existing {@link ConfusionMatrix.fromLabels} logic and
   * then merged, so per-shard counting follows the same rules as whole-batch
   * statistics.
   * @param actual - Actual (true) labels of the shard, rows of the matrix
   * @param predicted - Predicted labels of the shard, columns of the matrix
   * @return This accumulator, for chaining
   */
  addLabels(actual: T[], predicted: T[]): ConfusionMatrixAccumulator<T> {
    return this.addShard(ConfusionMatrix.fromLabels(actual, predicted));
  }

  /**
   * Alias of {@link ConfusionMatrixAccumulator.addLabels} for the common
   * "one batch of labels" call style.
   * @param actual - Actual (true) labels of the batch
   * @param predicted - Predicted labels of the batch
   * @return This accumulator, for chaining
   */
  addBatch(actual: T[], predicted: T[]): ConfusionMatrixAccumulator<T> {
    return this.addLabels(actual, predicted);
  }

  /**
   * Add any supported shard: a matrix shard, a {@link ConfusionMatrix},
   * another accumulator, or raw `{ actual, predicted }` label pairs.
   *
   * Also accepts the two label arrays directly: `add(actual, predicted)` is
   * shorthand for {@link ConfusionMatrixAccumulator.addLabels}.
   * @param shardOrActual - The shard result, or the actual labels
   * @param [predicted] - The predicted labels when called with two arrays
   * @return This accumulator, for chaining
   */
  add(shard: ShardInput<T>): ConfusionMatrixAccumulator<T>;
  add(actual: T[], predicted: T[]): ConfusionMatrixAccumulator<T>;
  add(
    shardOrActual: ShardInput<T> | T[],
    predicted?: T[],
  ): ConfusionMatrixAccumulator<T> {
    if (Array.isArray(shardOrActual) && predicted !== undefined) {
      return this.addLabels(shardOrActual, predicted);
    }
    const shard = shardOrActual as ShardInput<T>;
    if (shard instanceof ConfusionMatrixAccumulator) {
      return this.addShard({
        matrix: shard.getMatrix(),
        labels: shard.getLabels(),
      });
    }
    if (isLabelPairShard(shard)) {
      return this.addLabels(shard.actual, shard.predicted);
    }
    return this.addShard(shard);
  }

  /**
   * Alias of {@link ConfusionMatrixAccumulator.add}.
   * @param shard - The shard result to ingest
   * @return This accumulator, for chaining
   */
  update(shard: ShardInput<T>): ConfusionMatrixAccumulator<T> {
    return this.add(shard);
  }

  /**
   * Merge another matrix shard or accumulator into this one. Alias of
   * {@link ConfusionMatrixAccumulator.addShard} for matrix inputs and of
   * {@link ConfusionMatrixAccumulator.add} for accumulator inputs.
   * @param shard - The shard or accumulator to merge
   * @return This accumulator, for chaining
   */
  merge(
    shard:
      | ConfusionMatrix<T>
      | ConfusionMatrixShard<T>
      | ConfusionMatrixAccumulator<T>,
  ): ConfusionMatrixAccumulator<T> {
    return this.add(shard);
  }

  /**
   * Stream-style alias for {@link ConfusionMatrixAccumulator.add}.
   * @param shard - The shard result to receive
   * @return This accumulator, for chaining
   */
  push(shard: ShardInput<T>): ConfusionMatrixAccumulator<T> {
    return this.add(shard);
  }

  /**
   * Build a fresh {@link ConfusionMatrix} from the accumulated counts. The
   * returned matrix is an independent snapshot: further additions to the
   * accumulator do not affect it. All existing metrics are available on the
   * returned instance and match those of a matrix built from the whole batch.
   */
  toConfusionMatrix(): ConfusionMatrix<T> {
    return new ConfusionMatrix<T>(this.getMatrix(), this.getLabels());
  }

  /**
   * Alias of {@link ConfusionMatrixAccumulator.toConfusionMatrix}.
   */
  getConfusionMatrix(): ConfusionMatrix<T> {
    return this.toConfusionMatrix();
  }

  /**
   * Alias of {@link ConfusionMatrixAccumulator.toConfusionMatrix}.
   */
  build(): ConfusionMatrix<T> {
    return this.toConfusionMatrix();
  }

  /**
   * Get the canonical label order used by the produced matrix (a copy).
   * With a `sort` option this is the sorted order; with fixed `labels` it is
   * the provided order; otherwise it is the order in which classes were first
   * encountered. Label identity always uses strict equality.
   */
  getLabels(): T[] {
    return [...this.canonicalLabels()];
  }

  /**
   * Get the accumulated confusion matrix aligned with {@link
   * ConfusionMatrixAccumulator.getLabels} (a fresh copy). Rows are actual
   * labels and columns predicted labels.
   */
  getMatrix(): number[][] {
    const labels = this.canonicalLabels();
    const order = labels.map((label) => this.labels.indexOf(label));
    return order.map((actualIndex) =>
      order.map((predictedIndex) => this.matrix[actualIndex][predictedIndex]),
    );
  }

  /**
   * Get the total number of accumulated samples (sum of all cells).
   */
  getTotalCount(): number {
    let total = 0;
    for (const row of this.matrix) {
      for (const value of row) {
        total += value;
      }
    }
    return total;
  }

  /**
   * Get the number of distinct classes currently tracked.
   */
  getClassCount(): number {
    return this.labels.length;
  }

  /**
   * Get the accumulated count for the given actual and predicted labels.
   * @param actual - The true label (row)
   * @param predicted - The predicted label (column)
   * @throws if either label is not tracked
   */
  getCount(actual: T, predicted: T): number {
    const actualIndex = this.labels.indexOf(actual);
    const predictedIndex = this.labels.indexOf(predicted);
    if (actualIndex === -1 || predictedIndex === -1) {
      throw new Error('The label does not exist');
    }
    return this.matrix[actualIndex][predictedIndex];
  }

  /**
   * Resolve a label to its internal index, registering it when the accumulator
   * is dynamic. Returns `-1` when the label is outside a fixed label set.
   * Lookup uses `indexOf`, i.e. the strict equality operator `===`, exactly
   * like {@link ConfusionMatrix.fromLabels}.
   */
  private resolveLabel(label: T): number {
    const index = this.labels.indexOf(label);
    if (index !== -1) {
      return index;
    }
    if (this.fixedLabels) {
      return -1;
    }
    const newIndex = this.labels.length;
    this.labels.push(label);
    this.matrix.push(new Array<number>(newIndex + 1).fill(0));
    for (let row = 0; row < newIndex; row++) {
      this.matrix[row].push(0);
    }
    return newIndex;
  }

  private canonicalLabels(): T[] {
    const comparator = this.sortComparator;
    if (comparator) {
      return [...this.labels].sort((a, b) => comparator(a, b));
    }
    return [...this.labels];
  }
}

/**
 * Order-independent aggregation of a collection of shards into one
 * confusion matrix. See {@link ConfusionMatrix.fromShards} for the static
 * entry point and {@link ConfusionMatrixAccumulator} for continuous feeding.
 * @param shards - Iterable of shard results
 * @param [options] - Accumulator options (`labels` and/or `sort`)
 */
export function aggregateShards<T extends Label>(
  shards: Iterable<ShardInput<T>>,
  options: ConfusionMatrixAccumulatorOptions<T> = {},
): ConfusionMatrix<T> {
  return ConfusionMatrix.fromShards(shards, options);
}

/**
 * Merge a collection of confusion matrices (each with its own local label
 * list and ordering) into a single confusion matrix.
 * @param matrices - Iterable of matrix shards or ConfusionMatrix instances
 * @param [options] - Accumulator options (`labels` and/or `sort`)
 */
export function mergeConfusionMatrices<T extends Label>(
  matrices: Iterable<ConfusionMatrix<T> | ConfusionMatrixShard<T>>,
  options: ConfusionMatrixAccumulatorOptions<T> = {},
): ConfusionMatrix<T> {
  return ConfusionMatrix.fromShards(matrices, options);
}

/**
 * Alias of {@link ConfusionMatrixAccumulator}.
 */
export const ConfusionMatrixAggregator = ConfusionMatrixAccumulator;

/**
 * Alias of {@link ConfusionMatrixAccumulator} emphasizing the streaming,
 * continuously-fed use case.
 */
export const StreamingConfusionMatrix = ConfusionMatrixAccumulator;

function createZeroMatrix(size: number): number[][] {
  return Array.from({ length: size }, () => new Array<number>(size).fill(0));
}

function readMatrixShard<T extends Label>(
  shard: ConfusionMatrix<T> | ConfusionMatrixShard<T>,
): ConfusionMatrixShard<T> {
  if (shard instanceof ConfusionMatrix) {
    return { matrix: shard.getMatrix(), labels: shard.getLabels() };
  }
  return shard;
}

function isLabelPairShard<T extends Label>(
  shard: ShardInput<T>,
): shard is ShardLabelPair<T> {
  return (
    typeof shard === 'object' &&
    shard !== null &&
    !('getMatrix' in shard) &&
    'actual' in shard &&
    'predicted' in shard &&
    Array.isArray(shard.actual) &&
    Array.isArray(shard.predicted)
  );
}
