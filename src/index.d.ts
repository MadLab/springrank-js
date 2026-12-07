export interface Comparison {
  readonly winner: string;
  readonly loser: string;
  readonly weight?: number;
}

export interface SpringRankOptions {
  readonly players?: readonly string[];
  readonly alpha?: number;
  readonly beta?: number;
  readonly maxBeta?: number;
  readonly tolerance?: number;
  readonly maxIterations?: number;
}

export interface SpringRankFit {
  readonly scores: ReadonlyMap<string, number>;
  readonly beta: number;
  readonly diagnostics: {
    readonly iterations: number;
    readonly converged: boolean;
    readonly relativeResidual: number;
  };
  predict(a: string, b: string): number;
}

export function fitSpringRank(comparisons: readonly Comparison[], options?: SpringRankOptions): SpringRankFit;
