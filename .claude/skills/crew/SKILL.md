---
name: crew
description: Run one YuHou task through the agent crew - plan, delegate to the domain agents, verify, then show the owner a review package.
argument-hint: <task>
disable-model-invocation: true
---
Task: $ARGUMENTS

You are the lead. `AGENTS.md` applies in full. Do not write domain code yourself.

1. **Plan.** State the goal as a measurable result, the agents needed, the
   files each one will touch, and the order. Use the fewest agents that work, often one. Stop and wait for the
   owner's approval.
2. **Delegate.** Agents see none of this conversation, so give each a full brief: goal, files, limits, the check that must pass.
   - In parallel: reading and research, or edits with no shared file and no dependency.
   - In sequence: anything that crosses a domain. Normal order: mech-cad, sim-dynamics, rl-control, firmware-rt.
   - If an agent needs a file outside its folders, it reports back and you assign the owner of that folder.
3. **Verify.** Send the finished change to `verifier`. On FAIL, return the findings to the agent that wrote it.
   After two failed rounds, stop and tell the owner.
4. **Report.** You alone update `docs/DECISIONS.md` and the READMEs. Show the review package of `AGENTS.md` 1.1
   and wait for "ok, commit". No subagent runs git add, commit, push or tag.

