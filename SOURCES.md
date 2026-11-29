# Sources

We used the course examples as a starting point for the simulation structure and network updates. The sources below helped us implement the language model, evolutionary search, analysis and tests. We also added project-specific features (the context-budget check, fitness cache, simulator fingerprint and save/resume). The Python tools we used to build them are listed below.

## Course materials

Lecture slides from the Complex Systems course (autumn 2026):

- Lecture 2: Interactive simulation of complex systems and introduction to cellular automata  
(synchronous simulation and state updates)

- Lecture 4: Network models part 1  
(network structures and dynamics on networks)

- Lecture 5: Network models part 2  
(network properties and measurements)

- Lecture 6: Agent-based models  
(individual agents, states and interactions)

- Lecture 7: Artificial evolution  
(evolutionary algorithms, fitness, selection and mutation)

- Lecture 9: Agentic AI ecosystems: LLMs, persistent agents and collective behavior  
(LLM agents and communication networks)

Course textbook and example code:

- Sayama (2015), Introduction to the Modeling and Analysis of Complex Systems  
https://knightscholar.geneseo.edu/oer-ost/14/ (simulation, cellular automata and network models)

- PyCX: Python-based CompleX systems simulations  
https://github.com/hsayama/PyCX (simulation structure and network update examples)

## Simulation and model responses

- Ollama Python library  
https://github.com/ollama/ollama-python (language model integration and client usage)

- Ollama documentation  
https://docs.ollama.com/ (model settings, structured outputs, context windows and API responses)

- JSON Schema  
https://json-schema.org/understanding-json-schema/ (structured model responses)

- Llama 3.1 (8B) on Ollama  
https://ollama.com/library/llama3.1:8b (the language model used in the simulation)

- MIT OpenCourseWare, Introduction to Algorithms  
https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/pages/lecture-notes/ (breadth-first and depth-first search for information propagation and network connectivity)

## Evolutionary search

- Luke (2013), Essentials of Metaheuristics (2nd ed.)  
https://people.cs.gmu.edu/~sean/book/metaheuristics/ (genetic algorithms, selection, elitism and graph mutation)

- Miller & Goldberg (1995), Genetic Algorithms, Tournament Selection, and the Effects of Noise  
https://www.complex-systems.com/abstracts/v09_i03_a02/ (tournament selection and fitness evaluations)

- scikit-learn documentation  
https://scikit-learn.org/stable/modules/cross_validation.html (evaluating performance on separate test data)

## Network measurements

- NetworkX documentation  
https://networkx.org/documentation/stable/ (diameter, average shortest-path length, betweenness centrality, clustering coefficient and degree)

## Saving and experiment settings

- Python 3.13 documentation  
https://docs.python.org/3.13/ (standard library tools used throughout the project, including `json`, `random`, `hashlib`, `os`, `argparse`, `statistics`, `pathlib`, `subprocess`, `platform` and `importlib.metadata`)

These tools support reproducible task generation, result storage, command-line arguments, experiment metadata, fitness caching and simulator fingerprinting.

## Figures

- NetworkX documentation  
https://networkx.org/documentation/stable/ (graph construction, drawing and node layouts)

- Matplotlib documentation  
https://matplotlib.org/stable/ (visualization and figure generation)

## Tests

- pytest documentation  
https://docs.pytest.org/en/stable/ (assertions, fixtures, temporary directories, monkeypatching and parametrized tests)

`DeterministicClient` implements our record-merging rules in plain Python, allowing the simulation to be tested without Ollama.

## Background and related work

- Hagberg, Schult & Swart (2008), Exploring Network Structure, Dynamics, and Function using NetworkX  
https://doi.org/10.25080/TCWV9851 (the NetworkX library)

- Mason & Watts (2012), Collaborative Learning in Networks  
https://pmc.ncbi.nlm.nih.gov/articles/PMC3271930/ (the relationship between network structure and collective performance)

- Zhuge et al. (2024), GPTSwarm: Language Agents as Optimizable Graphs  
https://arxiv.org/abs/2402.16823 (optimization of LLM agent networks)

- Zhang et al. (2025), G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks  
https://arxiv.org/abs/2410.11782 (communication topology design for LLM agents)

- Grattafiori et al. (2024), The Llama 3 Herd of Models  
https://arxiv.org/abs/2407.21783 (the language model family used in the simulation)
