//! Fixed streams of reachable poses and independent starts for IK tests and benchmarks.

use liebe::kinematics::Chain;
use liebe::{Se3, Vector};
use liebe_solve::LmOptions;
use liebe_solve::ik::{AnalyticSeeds, IkProblem, IkSolution};

pub(super) const STARTS: usize = 16;
pub(super) const TARGETS: usize = 200;
pub(super) const SEED: u64 = 0x5eed;

pub(super) fn options() -> LmOptions<f64> {
    LmOptions { max_iterations: 200, ..LmOptions::default() }
}

pub(super) fn limited<const N: usize>(chain: Chain<f64, N>, limit: f64) -> Chain<f64, N> {
    chain.with_limits(Vector([-limit; N]), Vector([limit; N]))
}

pub(super) struct Samples(pub(super) u64);

impl Samples {
    pub(super) fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn joints<const N: usize>(
        &mut self,
        lower: &Vector<f64, N>,
        upper: &Vector<f64, N>,
    ) -> Vector<f64, N> {
        Vector::from_fn(|i| self.uniform(lower[i], upper[i]))
    }
}

pub(super) struct Trial<const N: usize> {
    pub target: Se3<f64>,
    pub problem: IkProblem<f64>,
    pub starts: Vec<[f64; N]>,
}

pub(super) fn trials<const N: usize>(
    arm: &Chain<f64, N>,
    seed: u64,
    starts: usize,
) -> impl Iterator<Item = Trial<N>> {
    let (lower, upper) = arm.limits();
    let mut samples = Samples(seed);
    std::iter::repeat_with(move || {
        let target = arm.forward(&samples.joints(&lower, &upper));
        let starts = (0..starts).map(|_| samples.joints(&lower, &upper).0).collect();
        let problem = IkProblem::from(arm).pose(arm.end_effector(), target, 1.0);
        Trial { target, problem, starts }
    })
}

impl Trial<6> {
    /// Independent reference for the random UR5 cases, all of which have finite costs.
    pub fn serial(&self) -> IkSolution<f64> {
        self.starts
            .iter()
            .map(|q| self.problem.solve(q, &options()))
            .min_by(|a, b| {
                a.summary()
                    .final_cost()
                    .partial_cmp(&b.summary().final_cost())
                    .expect("numeric cost")
            })
            .expect("at least one start")
    }

    pub fn mixed(&self, seeds: &AnalyticSeeds<f64>) -> IkSolution<f64> {
        let starts = seeds.starts(&self.target).chain(self.starts[..4].iter().copied());
        self.problem.solve_multistart(starts, &options())
    }
}
