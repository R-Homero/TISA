# TISA
Version 2024-June-5.

Contains all the functions needed to calculate the free energy of a pyRETIS Molecular Dynamics simulation with LAMMPS.
Three files are necessary:
	1. TIS_Analyzer.py
		Implementation of transition interface sampling (TIS) for a process composed of either one (AB) or two (AB and BC) 
		parts, each of them divided as well into two (forward and backward). The script calls the RETIS class functions for the analysis.
		To run the analysis, the path of the input file must be parsed.
	2. Input file
		Contains the description of the system and paths of the pyRETIS outputs. Name must be ~.in or in.~ \n
	3. Figues.mplstyle
		Format file for matplotlib figures. Must be in same directory as TISa.py.

Comments
----------