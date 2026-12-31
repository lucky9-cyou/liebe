import Lean
import LiebeProofs

/-! Check all theorem declarations imported by the library root, including
generated lemmas. Checking transitive dependencies also catches proofs that
use a placeholder through a helper in another module. -/

open Lean

run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  let mut dependencies : NameSet := {}
  let mut modules : NameSet := {}
  for (name, decl) in env.constants do
    let some idx := env.getModuleIdxFor? name | continue
    let modName := env.header.moduleNames[idx.toNat]!
    unless (`LiebeProofs).isPrefixOf modName do continue
    if decl.isAxiom then throwError "project axiom {name} in {modName}"
    unless decl.isTheorem do continue
    modules := modules.insert modName
    count := count + 1
    for dependency in (← collectAxioms name) do
      unless [`propext, `Classical.choice, `Quot.sound].contains dependency do
        throwError "unexpected axiom {dependency} in {name} from {modName}"
      dependencies := dependencies.insert dependency
  if count == 0 then throwError "no theorems checked"
  logInfo m!"{count} theorem declarations across {modules.toList.length} modules depend on {dependencies.toList}"
