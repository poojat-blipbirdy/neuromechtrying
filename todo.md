isn't this experiment unrealistic if the behavoiral modules aren't used? how about adding those later as sensory information gratly affeted neurological behaviors. Same for modular. Shoudl modular go in CTRNN or CPG? Original paper goes CPG but if you had to keep it realistic neurologically to a wide spead of animals which place does it go? dont tell me the answer and direct me to a paper instead. 

It's important to test modular vs non modular for some modules and not others (vary which modules are being tested, aka test neuro-logic) as all animals are built different and exhibit different behaviors.  

Yes—if the claim is about diverse, morphology-dependent behaviors, the current experiment is too narrow.** It is still useful as a minimal forward-locomotion baseline, ut it does not test the paper’s behavior-specific modules, or whether modules help some morphologies and tasks but not others. In particular, adding sensory channels is not the same as adding a behavioral module; the experiment should keep those hypotheses distinct.

I won’t choose whether a module belongs in the CPG or the CTRNN. These papers give you useful competing ideas to evaluate:

1. **Thor & Manoonpong, “Versatile modular neural locomotion control with fast learning” (2022).** Start with the methods and supplement: identify what is shared across behaviors, what changes between them, and what the learning algorithm adjusts. [Paper](https://doi.org/10.1038/s42256-022-00444-0)
2. **Kiehn, “Decoding the organization of spinal circuits that control locomotion” (2016).** Read for locomotor circuit organization and sensory contributions. As you read, separate evidence about circuit function from assumptions about how to represent it in a model. [Review](https://doi.org/10.1038/nrn.2016.9)
3. **Grillner, “Biological pattern generation: The cellular and computational logic of networks in motion” (2006).** Useful background on rhythm generation, network structure, and sensory influence. [Review](https://doi.org/10.1016/j.neuron.2006.11.008)
4. **Tresch & Jarc, “The case for and against muscle synergies” (2009).** A helpful check against treating “module” or “primitive” as an established biological fact. [Review](https://doi.org/10.1016/j.conb.2009.09.002)

A way to turn your question into an experiment—without presupposing the answer:

- First make a **behavior × morphology applicability matrix**. Choose tasks that are relevant to each morphology based on your biological question; don’t require every morphology to perform every behavior.
- For each selected task, compare a non-modular controller with specified modular alternatives, including the placements you want to test. Add a **module-ablation condition**: remove or silence the candidate module while keeping the rest of the controller and evaluation conditions fixed.
- Test sensory effects separately: compare feedback available versus removed or controlled. That can distinguish an effect of sensory input from an effect of the controller’s organization.
- Match training budget, initial conditions, actuators, and evaluation seeds. Report success/failure, displacement or task completion, stability, effort, and transitions—not an “accuracy” score unless you define a classification task.
- Begin with one behavior and a small set of morphologies. Expand the matrix only where the behavior is scientifically relevant.

The first design decision to settle is what counts operationally as a **module** in your experiment—an independently evolving neural state, an oscillator, a task-specific policy, a gated pathway, or something else. Defining that before implementation will let you test modular versus non-modular control rather than simply comparing differently named networks.  

## TO DO

why is sensory data fixed? later it needs to become proriocpeption. 

train current morphology [h1,q2,b3] on terrain 1 2 3 each 

this is what has been done:

train on morph & terrain flat test on  terrain rough. cpg-rbfn, ctrfn + cpg, and and ctrfn for each. confirm, anythign else?

now from here direction? modularity? train here there everywhere? get other two trianed to walk in a straight right path?

ok we're going to try somethign new. we are going to find inveriance via ML, which will discover.

normalize morph, & all.

terrain generation--> we can do it algorithmically via randomization or mujoco has a tutorial on terrain generation or use terrain-generation folder.

important to matematrize the ai. as each qork differently, and bioloicalize it. Needs biological property-izing&normalizing as modularity & everything is controversial and complex. 

every primciple generated is to be throught of as candidate/theoretical and low-dim rather than fundamentally established 





#### ---

get into math, find invariance, find law that's the same; cross morphology and cros terrain tests for candidate principles, change morphology movement entirely and find if still exists. derive stuff and find if still holds? also find invariance. normalize pca, normalize physics, evelutionalry insights, runs, sims, ancheck traina and test data and get ways they choose to evolve. 

larval develpoemtn = RL? future work.