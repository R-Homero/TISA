from __future__ import annotations
from multiprocessing.resource_sharer import stop
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib as mpl
import subprocess
import sys
import math
import os
import time
import warnings
from collections import defaultdict
from decimal import *
from datetime import timedelta
import pathlib
from natsort import natsorted 
from numpy.typing import ArrayLike
import argparse
import re


#? ########################################################################################################
class RETIS:
    '''
    Version 2024-4-3.

    Contains all the functions needed to calculate the free energy of a pyRETIS Molecular Dynamics simulation with LAMMPS.
    Three files are necessary: \n
        1. TISA.py
            Implementation of transition interface sampling (TIS) for a process composed of either one (AB) or two (AB and BC) 
            parts, each of them divided as well into two (forward and backward).
            To run the analysis, the path of the input file must be parsed. \n
        2. Input file
            Contains the description of the system and paths of the pyRETIS outputs. Name must be ~.in or in.~ \n
        3. Figues.mplstyle
            Format file for matplotlib figures. Must be in same directory as TISa.py. \n

    Comments
    ----------
    
    '''
    def is_scientific_notation(s):
        s = str(s)
        return bool(re.match(r'^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$', s))

    def query_yes_no(question:str, default="yes"):

        valid = {"yes": True, "y": True, "Y": True, "no": False, "n": False,"N": False}
        if default is None:
            prompt = " [y/n] "
        elif default == "yes":
            prompt = " [Y/n] "
        elif default == "no":
            prompt = " [y/N] "
        else:
            raise ValueError("invalid default answer: '%s'" % default)

        while True:
            sys.stdout.write(question + prompt)
            choice = input().lower()
            if default is not None and choice == "":
                return valid[default]
            elif choice in valid:
                return valid[choice]
            else:
                sys.stdout.write("Please respond with 'yes' or 'no' " "(or 'y' or 'n').\n")

    def TrajectoryInformation2(Data:list,Temperature:int,Prints:bool,Natoms:int) -> ArrayLike:
        '''
        Calculates the energies and initial probabilities of accepted paths on passed file.

        Parameters
        ----------
        Data: list
                In this order: file name, histogram information, number of bins.
                The histogram information is composed by (in this order): average energy, 
                basis energy dataframe, histogram categories (or bins).
        Temperature: int or float
                Temperature of the system.
        Prints: bool
                Disiplay (or not) status messages.
        Natoms: int
                Number of atoms in the system.
        
        Returns
        -------
        data_array: ArrayLike
                Array with all information of selected paths.
                On each row: cycle, o_parameter, length, energy, initial_probability
        
        See Also
        --------
        PathEnsembles function
        '''
        
        fname     = Data[0]
        Histdata  = Data[1]
        hist_bins = Data[2]

        E0_mean = Histdata[0]
        df      = Histdata[1]
        cats    = Histdata[2] #? categories
        
        temp = Temperature
        k    = 8.617333262e-5
        
        beta = 1/(k*temp)

        dict_files = {}
        Cycle, EV, Lambdas, Lengths, Probability = [], [], [], [], []
        name = fname.split(os.path.sep)[-1]
        lines_efiles = open(fname,'r').readlines()
        Name = os.path.split(fname)[1]
        if Prints==True: print('File:',Name)
        # ++++++++++++++++++++++++++ L_max, Cycle, L_max, Length, Energy +++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        for i in range(len(lines_efiles)):
            if 'ACC, move: (\'sh' in lines_efiles[i] and i < len(lines_efiles) -1:
                vals = lines_efiles[i].split()
                cycleNum = int(vals[2].replace(',', ''))
                Cycle.append(cycleNum)
                if lines_efiles[i+2].lstrip().startswith('0') and len(lines_efiles[i+2].split()) == 3:
                    vals_d = lines_efiles[i+2].split()
                    Kinetic = float(vals_d[1])
                    Potential = float(vals_d[2])
                    Energy =  Potential + Kinetic #- E0_mean
                    EV.append(Energy)
                elif lines_efiles[i+2].lstrip().startswith('0') and len(lines_efiles[i+2].split()) > 3:
                    vals_d = lines_efiles[i+2].split()
                    Enthalpy = float(vals_d[3])
                    Volume = float(vals_d[4])
                    if Enthalpy == 'nan': print('Careful here!') 
                    Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) - E0_mean
                    EV.append(Energy)  #np.abs(Energy))
        if Prints==True:
            print('-~- WARNING: No ACC paths in this file! -~-') if len(Cycle) == 0 else print('--- Accepted paths:',len(Cycle))
            print('-> Energies done')
        fnamep = fname.replace('energy_','pathensemble_')
        lines_pfiles = open(fnamep,'r').readlines()
        for j in range(len(lines_pfiles)):
            if 'ACC sh' in lines_pfiles[j]:
                paths = lines_pfiles[j].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                Lambdas.append(l_max) 
                Lengths.append(lent)
        if Prints==True: print('-> Lengths done')
        # ++++++++++++++++++++++++++ Initial probability +++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        for i in EV:
            ce = cats.contains(i)  
            if not any(ce) == True:
                if    i < cats[0].left: location = np.array(hist_bins*[False]); location[0] = True 
                elif  i > cats[-1].right:location = np.array(hist_bins*[False]); location[-1] = True
                prob = df['Freq'][location]*cats.length[location]
            else: 
                prob = df['Freq'][ce]*cats.length[ce]
            Probability.append(prob.values[0])
        if Prints==True: print('-> Probabilities done')

        #* Create array of the selected data 
        #? cycle, o_parameter, length, energy, initial_probability
        data = list(zip(Cycle,Lambdas,Lengths,EV,Probability))
        data_array = np.array(data)
        key = str(name.strip('energy_.txt'))
        dict_files[key] = data_array
        
        return data_array

    def BrownianProbability(Data):
        getcontext().prec = 28
        fname = Data[0]
        T = Decimal(Data[1])
        timestep = Decimal(Data[2])*Decimal(2.15634977232e-12)
        gamma = Decimal(Data[3])
        mass = Decimal(39.948/1000)
        k = 1 
        beta = Decimal(1/(k*500))
        sig = Decimal(2*k*T*timestep/(mass*gamma))
        cte = Decimal(1/Decimal(math.sqrt(2*Decimal(math.pi)*sig)))

        #? Uncomment if you want normal float numbers
        # fname = Data[0]
        # T = float(Data[1])
        # timestep = float(Data[2])
        # gamma = float(Data[3])
        
        # k = float(8.617333262e-5)
        # beta = float(1/(k*500))
        # sig = float(2*k*T*timestep/gamma)
        # print(type(k),type(beta),type(sig),type(math.pi))
        # cte = float(1/float(math.sqrt(2*float(math.pi)*sig)))

        name = fname.split(os.path.sep)[-1]

        lines_ofiles = open(fname,'r').readlines()
        Probs = []
        for i in range(len(lines_ofiles)):
            if 'ACC, move: (\'sh' in lines_ofiles[i]:
                inc = 2
                Pti = []  
                while not lines_ofiles[i+inc+1].startswith("# Cycle"):# and inc+i+1 <= len(lines_ofiles) -1:
                    o_values = lines_ofiles[i+inc].split()
                    f_values = lines_ofiles[i+inc+1].split()
                    po = Decimal(o_values[1])
                    pf = Decimal(f_values[1])
                    deltaX = (pf - po)*Decimal(3.405e-10)
                    deltaV = 4*po*(po**2-1)
                    der = (timestep/(mass*gamma))*(deltaV)
                    expo = -(deltaX+der)**2/(2*sig)
                    Pti.append(expo)
                    i +=1
                    if inc+i+1 > len(lines_ofiles)-1:   
                        break 
                Pt = cte*Decimal(math.exp(np.sum(np.array(Pti))))
                Probs.append(Pt) 
                Prob_array = np.array(Probs)

        return Prob_array

    def PathEnsemble(Path:str,Interfaces:list,Temperature:int,Natoms:int,FigurePath:str,State:list) -> tuple[dict,list]:
        '''
        Reads the energy.txt and pathensemble.txt files to obtain the information of the accepted trajectories.
        First creates the energy histogram to later use it and assign an initial probability to each path. The 
        bootstrap collections are created using the accepted files only after all the data is stored.

        Parameters
        ----------
        Path: str
                Path of the .txt files. 
        Interfaces: list
                Original interfaces between stable states of the system.
        Temperature: int
                Temperature of the system.
        Natoms: int
                Number of atoms.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)

        Returns
        -------
        Bootstrap collections, histogram data and pathbank: tuple
                Paths_complete_info:  dict
                Histograma:           list
                PathBank:             ArrayLike
        '''

        d={}
        temp = Temperature
        # ###########################################################################
        Fnames = [str(f) for f in os.listdir(Path) if f.startswith('energy_')]
        Fnames = natsorted(Fnames)
        #? Remove file(s) of directory 000
        Fnames[:] = [x for x in Fnames if "_0_" not in x] if os.path.isfile(Path+'energy_0_000.txt') == True else [x for x in Fnames if "000" not in x] 
        Fnames = [Path+name for name in Fnames]
        flog.write('============================================\n')
        flog.write('Starting creation of histogram\n')
        hist_bins = 100
        Histograma = RETIS.EnergyBasisHistogram(path=Path,Natoms=Natoms,Temperature=temp,n_bins=hist_bins,FigurePath=FigurePath,State=State)
        EnergyFiles = list(zip(Fnames,len(Fnames)*[Histograma],len(Fnames)*[hist_bins]))
        flog.write('.\n')
        flog.write('.\n')
        flog.write('Histogram created\n')
        # ###########################################################################
        flog.write('============================================\n')
        flog.write('Starting creation of ensembles\n')
        starttime = time.perf_counter()
        for i in range(len(Fnames)):
            # print('====')
            starttime = time.perf_counter()
            test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Natoms=Natoms,Prints=False)
            duration = timedelta(seconds=time.perf_counter()-starttime)
            # print('-> Time: ',duration)
            d[i] = test
            # print('-- Status: success! --')
        
        #* Check for empty FILES
        empty_keys = []
        for i in range(len(d)):
            res = not bool(len(d[i]))
            if res == True: empty_keys.append(i)
        [d.pop(k, None) for k in empty_keys]
        #! Create single array with all accepted paths. Modification added on 6-Oct-2023
        if not d:
            flog.write('  Zero accepted paths found.\n')
            flog.write('  Stopping calculation.\n')
            exit()
        PathBank = np.concatenate([val for val in d.values()]) 
        #! 
        flog.write('-~- WARNING: Histogram bins fixed to ' + str(hist_bins) + ' -~-\n')
        Paths_complete_info =RETIS.DoEnsembles(Histograma[1],d,Interfaces)
        flog.write('Ensembles created\n')
        duration = timedelta(seconds=time.perf_counter()-starttime)
        flog.write('   Time :'+ str(duration)+'\n')
        # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        flog.write('===\n')
        flog.write('Number of paths p/ensemble on initial dataset\n')
        for i in range(1):    
            flog.write('---\n')
            for ensemble in Paths_complete_info[i].keys():
                number = ensemble.strip('Ensemble_')
                flog.write(' -- Ensemble '+str(number)+': '+ str(len(Paths_complete_info[i][ensemble])) +' paths\n')
        # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

        return Paths_complete_info, Histograma, PathBank

    def DirectoryZeroPaths(Path:str,Temperature:int,Histograma:tuple,NumberAtoms:int) -> tuple[ArrayLike,float]:
        '''
        Reads all the .txt files of the basis state and returns only the paths order parameter and probability. 

        Parameters
        ----------
        Path: str
                Directory of files.
        Temperature: int
                Temperature of the system.
        Histograma: tuple
                Average energy, energy values and categories of the basis histogram.
        NumberAtoms: int
                Number of atoms.
                
        Returns
        -------
        Starting_basis: ArrayLike
                Array with maximum order parameter and normalized initial probability of paths.
                Shape of array is N x 2, with N the number ofof accepted paths. 
        l_avrg_minus:   float
                Average lenght of stable state paths.
        Starting_basis_complete: ArrayLike
                Array with all information of the accepted paths.
        
        '''
        
        d={}
        temp = Temperature
        # ###########################################################################
        Fnames = [str(f) for f in os.listdir(Path) if f.startswith('energy_0_')]
        if len(Fnames)==0:
            Fnames = [str(f) for f in os.listdir(Path) if f.startswith('energy_000')] 
        Fnames = natsorted(Fnames)
        Fnames = [Path+name for name in Fnames]
        
        #* The histogram is the same for the ensembles and for the basis
        hist_bins = 100
        EnergyFiles = list(zip(Fnames,len(Fnames)*[Histograma],len(Fnames)*[hist_bins]))
        # ###########################################################################
        Merged_dictionary = []
        for i in range(len(Fnames)):
            test = RETIS.TrajectoryInformationBasis(Data=EnergyFiles[i],Temperature=temp,Natoms=NumberAtoms)
            if np.size(test) != 0: Merged_dictionary.append(test)
        
        Starting_basis_complete = np.vstack(Merged_dictionary)
        l_avrg_minus = sum(Starting_basis_complete[:,2])/len(Starting_basis_complete[:,2])
        Starting_basis_complete[:,4] /= sum(Starting_basis_complete[:,4])
        Starting_basis = np.array(list(zip(Starting_basis_complete[:,1],Starting_basis_complete[:,4])))
        
        return Starting_basis, l_avrg_minus, Starting_basis_complete

    def ProbabilitiesID_Plot(Path:str,Interfaces:list,Ensembles:ArrayLike,Temperature:int,Histograma:tuple,Weights:list,Natoms:int) -> ArrayLike:
        '''
        Creates an array with the reweighted probabilities of all accepted paths. The paths are appended into the array in order
        of appearance.

        Parameters
        ----------
        Path: str
                Directory of files.
        Interfaces: list
                Original interfaces between stable states of the system.
        Ensembles: ArrayLike
                Array with the paths information already separated in ensembles.
        Temperature: int
                Temperature of the system.
        Histograma: tuple
                Contains the information of the energy basis histogram:
                Histograma[0] = E0_mean
                Histograma[1] = Energy values
                Histograma[2] = categories (or bins) 
        Natoms: int
                Number of atoms.
                
        Returns
        -------
        AllpathsProbabilities: ArrayLike
                Array of shape #-acc-paths x 2. The first column is the path ID, the second column is the normalized probability
        '''
        lbda = 0
        Temp = Temperature
        a = Ensembles[0]
        PathsReweighted, LambdasofPaths = [], []
        for i in a[:,1]:
            hm = []
            for j in range(len(Ensembles)-1): 
                #* Find if value is in ensemble
                condition = np.where(Ensembles[j][:,1] == i) 
                dat_i = Ensembles[j][condition]
                if np.shape(condition)[1] == 1:
                    #* Take probability and g-selector (bin) to make W*g*P_A
                    lbda = dat_i[0,1]
                    prob = dat_i[0,4]
                    if lbda >= Interfaces[-1]:
                        bin = 9
                    else:
                        bin = np.digitize(dat_i[0,1],Interfaces, right=True)
                    hm.append(Weights[bin-1]*prob) 
            #* Reweighted probability 
            Path_reweighted_i= sum(hm)
            PathsReweighted.append(Path_reweighted_i)
            LambdasofPaths.append(lbda)
        Enses = np.array(list(zip(LambdasofPaths,PathsReweighted)))

        Starting_basis = RETIS.DirectoryZeroPaths(Path,Temperature=Temp,Histograma=Histograma,NumberAtoms=Natoms)[0]
        Allpaths = np.concatenate((Starting_basis,Enses), axis=0)
        Allpaths[:,1] /= sum(Allpaths[:,1])
        AllpathsProbabilities = Allpaths[:,1]

        return AllpathsProbabilities
    
    def EnergyBasisHistogram2(path:str,Natoms:int,Temperature:int|float,n_bins:int,FigurePath:str,State:list) -> ArrayLike:
        '''
        Reads all energy.txt files on path and calculates the energies to create a histogram.

        Parameters
        ----------
        path: str
                Path to energy files. 
        Natoms: int 
                Number of atoms in the system.
        Temperature: int
                Temperature of the system.
        n_bins: int
                Number of bins to create the normalized energy histogram.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)

        Returns
        -------
        Histograma_data: Arraylike.
        Array of shpae (1,3). Elements of the array:
        Histograma_data[0,1] = float
        Histograma_data[0,1] = pd.DataFrame
        Histograma_data[0,1] = pd.IntervalIndex
        
        See Also
        --------
        HistogramData function in RETIS class
        '''
        
        k = 8.617333262e-5
        beta = 1/(k*Temperature)
        Energies=[]

        Restart_times = len([filename for filename in os.listdir(path) if filename.startswith("order_0_")])
        if Restart_times == 0:
            cycles = []
            with open(path + 'energy_000.txt') as file:
                    lines = file.readlines()
            
            for line_number, line in enumerate(lines):
                if 'ACC, move: (\'sh' in line:
                    cycles.append(line_number+2)
                    
            for step, cycle in enumerate(cycles):
                if cycle < len(lines):
                    i = 0
                    while '# Cycle:' not in lines[cycle+i]:
                    # while not lines[cycle+i].startswith("# Cycle"):
                        if 'nan' not in lines[cycle+i]:
                            if len(lines[cycle+i].split()) < 4:
                                Potential = float(lines[cycle+i].split()[1])
                                Kinetic = float(lines[cycle+i].split()[2])
                                Energy = Potential + Kinetic
                            else:
                                Enthalpy = float(lines[cycle+i].split()[3])
                                Volume = float(lines[cycle+i].split()[4])
                                Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume)  
                            Energies.append(Energy)
                        i += 1
                        if cycle+i >= len(lines):       # break loop when you reach the last line
                            break
        else:
            for restart in range(Restart_times):
                cycles = []
                with open(path + 'energy_0_00' + str(restart) + '.txt') as file:
                        lines = file.readlines()

                for line_number, line in enumerate(lines):
                    if 'ACC, move: (\'sh' in line:
                        cycles.append(line_number+2)
                for step, cycle in enumerate(cycles):
                    if cycle < len(lines):
                        i = 0
                        while '# Cycle:' not in lines[cycle+i]:
                            if 'nan' not in lines[cycle+i]:
                                Enthalpy = float(lines[cycle+i].split()[3])
                                Volume = float(lines[cycle+i].split()[4])
                                Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) 
                                Energies.append(Energy)
                            i += 1
                            if cycle+i == len(lines):  #? break loop when you reach the last line
                                break
        
        Part = State[0]
        Direction = State[1]
        Histograma_data = RETIS.HistogramData(Energies=Energies,n_bins=n_bins,Temp=Temperature,FigurePath=FigurePath,Part=Part,Direction=Direction)

        return Histograma_data
    
    def CrossingProbabilityPlot(DictEnsembles:dict,Parameters:list,Direction:bool,Part:bool,Temp:float,Weight:list,PathFig:str) -> True:
        '''
        Plots the crossing probability of the input data
        
        Parameters
        ----------
        Ensembles: dict
                Dictionary with the paths already separated in ensembles.
        Parameters: list
                Original interfaces used on pyRETIS. 
        Direction: bool
                Forward = True, Backward = False.
        Part: bool, optional
                0 (or False) or 1 (or True). For a process divided in two parts, 0 (default value) corresponds to AB and 1 to BA.
        Temp= int
                Temperature (K units) of the system.
        Weight: list
                List with probability weights of the ensembles
        PathFig: str
                Location chosen to save the figure.
                
        Returns
        -------
        True.
        Creates figure.
        '''
        # ########################################################################################################
        Ensembles = pd.DataFrame(dict([ (k,pd.Series(v,dtype='float64')) for k,v in DictEnsembles.items() ]))
        Test_interfaces = np.linspace(Parameters[0],Parameters[-1]+0.003,100)
        cross = np.where(Test_interfaces == Parameters[-1])
        Index_crossing = cross[0][0] if len(cross[0]) > 0 else np.abs(Test_interfaces - Parameters[-1]).argmin()        
        mins = []
        dict_curvas = {}
        crossing_p = 0
        if len(Ensembles.columns) == len(Parameters):
            Crossing_ensemble = len(Ensembles.columns) - 1
        else:
            print('WARNING: last ensemble is empty! No crossing paths.')
            print('Stopping calculation.')
            exit()
        
        for x in range(len(Ensembles.columns)):
            l_test,lambda_test, p_test,values = [], [], [], []
            lt_cross = []
            for path in Ensembles['Ensemble_'+str(x)]:
                if type(path) == str:
                    if 'nan' or 'NaN' not in path:
                        #? ['L_max', 'Energy', 'Bin', 'Prob_normalized','Length']
                        l_max = float(path.split(',')[1])#.replace('(', ''))
                        prob  = float(path.split(',')[4])
                        l_test.append((l_max,prob))
                        lambda_test.append(l_max)
                        p_test.append(prob)

                        if x < Crossing_ensemble:
                            lm_cross = float(l_max)
                            p_cross  = float(prob)
                            lt_cross.append((lm_cross,p_cross))

                elif type(path) == tuple:
                    if math.isnan(path[0]) == False or 'NaN' not in path:
                        l_max = float(path[1])
                        prob  = float(path[4])

                        l_test.append((l_max,prob))
                        lambda_test.append(l_max)
                        p_test.append(prob)

                        if x < Crossing_ensemble:
                            lm_cross = float(path[1])
                            p_cross  = float(path[4])
                            lt_cross.append((lm_cross,p_cross))

            p_test = [i for i in p_test if i != 0]
            mins.append(min(p_test))

            for i in Test_interfaces:
                test = []
                val = 0
                for l in l_test:
                    if l[0] > i:
                        test.append(l)
                        val += l[1]
                values.append(val)
                
            vals_last = 0
            if x < Crossing_ensemble:
                for l in lt_cross:
                    if l[0] >= Parameters[-1]:
                        vals_last += l[1]
                crossing_p += vals_last*Weight[-1]
            elif x == Crossing_ensemble:
                pass
            # *
            dict_curvas[x] = values
            if Direction == False:
                pass
                Test_interfaces2 = np.linspace(1-Test_interfaces[-1],1-Test_interfaces[0],100)
                Parameters2 = np.linspace(1-Parameters[-1],1-Parameters[0],10)
                values2 = list(reversed(values))
                plt.plot([Parameters2[x],Parameters2[x]], [np.log10(min(mins)),1],'k', linewidth=0.8)
            elif Direction == True:
                Test_interfaces2 = Test_interfaces
                Parameters2 = Parameters 
                values2 = values
                if x > 0 :
                    plt.plot([Parameters2[x],Parameters2[x]], [np.log10(min(mins)),1],'k', linewidth=0.8)
            
            plt.plot(Test_interfaces2,values2, label=str(x), linewidth=0.9)
        lims = Test_interfaces if Direction == True else np.linspace(1-Test_interfaces[-1],1-Test_interfaces[0],100)
        #? Ignore log(0) warnings
        warnings.filterwarnings('ignore')  
        # plt.tick_params(axis='both',direction='inout',length=6,width=0.5,labelsize=11,which='major', top=True, right=True)
        #? To add minor ticks, uncomment these 4 lines 
        # plt.minorticks_on()
        # plt.tick_params(axis='both',direction='inout',length=2.5,width=0.5,labelsize=11,which='minor', top=True, right=True)
        # plt.xticks(fontsize=8)
        # plt.yticks(fontsize=8)
        #? For legend box outside graph area, uncomment next 3 lines 
        # plt.legend(fancybox=True,frameon=False,prop={'size': 10},markerscale=0.02,loc=7,
        #    bbox_to_anchor=(1.2, 0.5),title='Ensemble')# loc="center right",
        # plt.subplots_adjust(right=0.83)

        if Part == 0 or Part == False:
            name = str(Temp) + 'K_Forward_A&B_process' if Direction == True else str(Temp) + 'K_Backward_A&B_process'
            loc_name = 'lower left' if Direction == True else 'lower right'
        elif Part == 1 or Part == True:
            name = str(Temp) + 'K_Forward_B&C_process' if Direction == True else str(Temp) + 'K_Backward_B&C_process'
            loc_name = 'lower right' if Direction == True else 'lower left'
        
        #? Plot format
        plt.xlim(min(lims),max(lims))
        plt.yscale("log")  #? Minimum of y-limit is np.log10(min(mins)
        plt.ylim(0,1)
        plt.gca().set_ylim(top=1)
        plt.xlabel('Order parameter', size=12)
        plt.ylabel('ln P$_A(\lambda|\lambda_i)$', size=12)
        plt.legend(framealpha=0.9,edgecolor='grey',title='Ensemble',loc=loc_name)
        plt.tight_layout()
        name = name + '.pdf'
        plt.savefig(PathFig / name) 
        plt.clf()
        plt.cla()
        plt.close()

        return 

    def Weights(Z_values:list,Prints:bool) -> list:
        '''
        Calculates the probability weights with the normalization constants obtained in the creation of ensembles

        Parameters
        ----------
        Z_values: list
                Normalization constants.
        Prints: bool
                Display (or not) prints.
        
        Returns
        -------
        w_i: list
                List of weights
        '''
        Normalization_df = pd.DataFrame(Z_values).T
        Interfaces_reached = len(Z_values) -1 if len(Z_values) > 2 else len(Z_values)
        w_i, w_j = [], []
        for i in range(1,Interfaces_reached):
            j = 0
            val = 0
            while j < i:
                j +=1 
                val += Normalization_df.iloc[0,1]/Normalization_df.iloc[0,j]
            w_j.append(Normalization_df.iloc[0,j]/Normalization_df.iloc[0,1])
            weights = 1/val
            w_i.append(weights)
        if Prints == True:
            flog.write('====\n')
            flog.write('       Weights calculated    \n')
            flog.write('  --- + ---------------------\n')
            for i,j in enumerate(w_i):
                flog.write('  w_'+str(i)+' |  '+str(j)+'\n')
                flog.write('  --- + ---------------------\n')
            flog.write('====\n')

        #* Weights plot 
        # plt.plot(range(len(w_i)),w_i,'o-')
        # plt.xlabel('interface')
        # plt.ylabel('$W_i$')
        # plt.show()

        return w_i

    def LastLine(File:str) -> list:
        with open(File, "rb") as file:
            try:
                file.seek(-2, os.SEEK_END)
                while file.read(1) != b'\n':
                    file.seek(-2, os.SEEK_CUR)
            except OSError:
                file.seek(0)
            last_line = file.readline().decode()

        return last_line

    def CrossingProbability(Ensembles:dict,Interfaces:list,Weights:list,**kwargs) -> float|dict:
        '''
        Calculates the crossing probability of the transition.

        Parameters
        ----------
        Ensembles: dict
                Path ensembles. The probability must be normalized.
        Interfaces: list
                Original interfaces between stable states.
        Weights: list
                Probability weights.
        Embedded: bool
                Optional. Used when the function is called inside any other function that is not Main.
                If True, sets the type of calculation to 'Original'.
        PerEnsemble: bool
                Optional. If True, the crossing probabilities per ensemble are returned in a list.
                        
        Returns
        -------
        Crossing_probs: float or dict
                Crossing probability. Float value if only one set of ensembles passed in input
        CrossingProb: list
                Crossing probability contribution of each ensemble. If PerEnsemble == False, list will
                be empty
        
        See Also
        --------
        Weights function
        '''
        Embedded = kwargs.get('Embedded', False)
        PerEnsemble = kwargs.get('PerEnsemble',False)
        Break_decision = kwargs.get('Break_decision',False)
        def prob(Ensembles,Weights,**kwargs):
            Crossing_ensemble = len(Interfaces) - 1
            PerEnsemble = kwargs.get('PerEnsemble',False)
            crossing_p = 0
            CrossingProb = []
            if len(Weights) >= 1:
                for En_num in Ensembles.items():
                    #? ['Cycle', 'L_max','Length','Energy','Probability']
                    l_max = En_num[1][:,1]
                    prob  = En_num[1][:,4]
                    vals_last = sum(prob[l_max >= Interfaces[-1]])
                    if En_num[0] < Crossing_ensemble: 
                        crossing_p += vals_last*Weights[-1]
                        if PerEnsemble == True:
                            CrossingProb.append(vals_last*Weights[-1])
                    elif En_num[0] == Crossing_ensemble: 
                        pass
            else:
                print('Error: weight list empty!')
                print('Stopping calculation.')
                exit()
            return crossing_p, CrossingProb

        if  len(Ensembles) == len(Interfaces):
            type = 'Original'
        elif len(Ensembles) > len(Interfaces):
            type = 'Bootstrap'
        elif Embedded == True:
            type = 'Original'
        elif Embedded == False:
            if Break_decision == True:
                return 
            elif Break_decision == False:
                print('WARNING: last ensemble is empty! No crossing paths.')
                print('Stopping calculation.')
                exit()

        if type == 'Original':
            if PerEnsemble == True:
                Crossing_probs = prob(Ensembles,Weights=Weights,PerEnsemble=PerEnsemble)
            elif PerEnsemble == False:
                Crossing_probs = prob(Ensembles,Weights=Weights)
        elif type == 'Bootstrap':
            Crossing_ps = {}
            Half    = int(len(Ensembles)/2)
            Quarter = int(Half/2)
            for key in range(Quarter):
                Prob_data1 = prob(Ensembles=Ensembles[key][1],Weights=Weights[key])
                Prob_data2 = prob(Ensembles=Ensembles[key+Quarter][1],Weights=Weights[key+Quarter])
                Prob_data3 = prob(Ensembles=Ensembles[key+Half][1],Weights=Weights[key+Half])
                Prob_data4 = prob(Ensembles=Ensembles[key+3*Quarter][1],Weights=Weights[key+3*Quarter])
                Crossing_ps[key]           = Prob_data1
                Crossing_ps[key+Quarter]   = Prob_data2
                Crossing_ps[key+Half]      = Prob_data3
                Crossing_ps[key+3*Quarter] = Prob_data4
            Crossing_probs = dict(sorted(Crossing_ps.items()))
        
        return Crossing_probs
    
    def CrossingTimesLambda(Path:str,InterfacesData:dict) -> ArrayLike:
        '''
        Creates an extense grid of order parameters to cover all space and calculates times of crossing
        for all accepted paths.

        Parameters
        ----------
        Path: str
                Path of the order.txt files.
        InterfacesData: dict
                Dictionary with global information of the interfaces used to test the crossing times.
                Key arguments are of type: 1: int|float, 2: int|float, 3:int, 4:bool

        Returns
        -------
        CrossingsPaths: ArrayLike
                Array with crossing times per lambda of each accepted path.
        '''
        
        #* Crossing times
        # Creates a N (# paths) x M (# interfaces) matrix. Each column is the crossing times per interface. 
        # When created, the columns must have (lambda,c_times), so they can be sorted from lowest to 
        # highest. This will allow for the probability per interface to be just:
        # PathsReweighted list x each column
        
        # The interfaces must be readjusted to sample the entire parameter space of the complete process.
        # This means the complete range is from the first interface of process AB minus some amount to
        # the last interface of the BC plus some increment.

        Firstpoint         = InterfacesData['In'] if 'In' in InterfacesData.keys() else 0
        Lastpoint          = InterfacesData['Fn']
        NumberofInterfaces = InterfacesData['N'] if 'N' in InterfacesData.keys() else 1000
        Direction          = InterfacesData['Forward']
        
        if Direction   == True:       #?Forward
            interfaces, dx = np.linspace(Firstpoint,Lastpoint,NumberofInterfaces, retstep=True)
        elif Direction == False:    #?Backward
            interfaces, dx = np.linspace(1-Lastpoint,1-Firstpoint,NumberofInterfaces, retstep=True)
        
        flog.write('Starting crossing times per path calculation\n')
        start          = time.perf_counter()
        CrossingsPaths = []
        Fnames2        = [str(f) for f in os.listdir(Path) if f.startswith('order_')]
        Fnames2        = natsorted(Fnames2)
        Fnames2        = [Path+name for name in Fnames2]
        for x,fname in enumerate(Fnames2):
            Name = os.path.split(fname)[1]
            flog.write('  - Reading file .................... ' + str(x+1) +' of ' + str(len(Fnames2)) +'\n') #, end='\r')
            flog.flush()
            lines_ofiles   = open(fname,'r').readlines()
            for i in range(len(lines_ofiles)):
                Order_list = []  
                if 'ACC, move: (\'sh' in lines_ofiles[i] and i < len(lines_ofiles) -1:
                    inc = 2
                    while not lines_ofiles[i+inc].startswith("# Cycle"):
                        o_values = lines_ofiles[i+inc].split()
                        o_i      = float(o_values[1])
                        Order_list.append(o_i)  #* Order parameter for path as function of time
                        i       +=1
                        if inc+i+1 > len(lines_ofiles):#-1:   
                            break 
                    #? Select the maximum value of order parameter reached by the path (l_max)
                    CrossingsPaths.append(float(max(Order_list))) 

                    for interfaz in interfaces:
                        ct_l = 0 #? Crossing times count
                        if interfaz < min(Order_list) or interfaz > max(Order_list): ct_l += 0 
                        else:
                            for val in range(len(Order_list)-1):
                                d = np.digitize(interfaz,[Order_list[val], Order_list[val+1]], right=True)
                                if d == 1: ct_l += 1 
                        CrossingsPaths.append(ct_l)
        #? Uncomment next lines to plot lambda vs time step
        #             plt.plot(range(len(Order_list)),Order_list)
        # plt.xlim(0,50)
        # plt.title('State '+str(process))
        # plt.show()
        flog.write('\n')
        #? Add one to columns for the identifier (l_max) column
        columns        = int(len(interfaces))+1        
        rows           = int(len(CrossingsPaths)/columns)
        CrossingsPaths = np.array(CrossingsPaths).reshape(rows,columns)
        CrossingsPaths =  CrossingsPaths[CrossingsPaths[:,0].argsort()] 
        duration = timedelta(seconds=time.perf_counter()-start)
        flog.write('-- Crossing times p/path calculated --\n')
        flog.write('   Time : ' + str(duration) + '\n')

        return CrossingsPaths
    
    def BootstrapCollections(IData:dict|list|ArrayLike,**kwargs) -> dict:
        '''
        Produces N bootstrap collections of the input data.

        Parameters
        ----------
        IData: list or Arraylike or dict
                Contains the datapoints of the original sample and their corresponding probabilities.
        Cycles: int, optional
                Number of bootstrap collections to create.

        Returns
        -------
        Bootstrap_collections: dict
                Dictionary with a different bootstrap group on each key.
        
        '''
        Bootstrap_collections = {}
        Bootstrap_cycles = kwargs.get('Cycles', 999)
        if not isinstance(IData,dict): 
            if isinstance(IData,tuple):
                Original_package         = IData
                P_weights                = IData[1]
            else:
                IData                    = np.array(IData) 
                Original_package         = IData                  #? Initial data-package
                P_weights                = IData[:,1]
            Bootstrap_collections[0] = Original_package           #? Initial data-package included
            Paths     = len(P_weights)
            if not len(P_weights) == len(IData):                  #? Sanity check
                flog.write('Unmatched dimensions in probabilities and trajectories arrays.\n')
                flog.write('Stopping\n')
                exit()
            if not isinstance(P_weights,list):
                P_weights = P_weights.tolist()
            for col in range(1,Bootstrap_cycles+1):
                r_choice = np.random.choice(Paths,Paths,replace=True,p=P_weights)
                Bootstrap_collections[col] = Original_package[r_choice]
        
        elif isinstance(IData,dict):
            # Original_package = dict([(k,np.array(v)) for k,v in IData.items()])
            Original_package = IData
            Bootstrap_collections[0] = Original_package
            for col in range(1,Bootstrap_cycles+1):
                Rand_dict = {}
                for key in IData.keys():
                    IData[key] = np.array(IData[key])
                    Paths = len(IData[key])
                    P_weights = IData[key][:,1]
                    r_choice = np.random.choice(Paths,Paths,replace=True,p=P_weights)
                    # a = [rnd.randrange(Paths) for n in range(Paths)]
                    Rand_dict[key] = IData[key][r_choice]
                Bootstrap_collections[col] = Rand_dict

        return Bootstrap_collections
    
    def HistogramData(Energies:ArrayLike,n_bins:int,Temp:str,FigurePath:str,Part:bool,Direction:bool) -> tuple[float,pd.DataFrame,pd.IntervalIndex]:
        '''
        Creates a normalized energy histogram with passed list of energies.

        Parameters
        ----------
        Energies: ArrayLike
                List with all energy values.
        n_bins: int
                Desired number of bins for histogram.
        Temp: int
                Temperature (K units) of the system.
        FigurePath: str
                Location to save the histogram figure.
        Direction: bool
                Direction of process. Forward = True, Backward = False.
        Part: bool
                0 (False) or 1 (True).

        Returns
        -------
        E0mean: float
                Average value of energy.
        Basis_df = pd.Dataframe
                Dataframe with all energy values.
        categories = pd.IntervalIndex
                Histogram bins

        '''
        #* Ei - Emean
        E0mean = np.nanmean(Energies)
        E_Emean = Energies - np.nanmean(Energies) #np.abs(Energies - np.nanmean(Energies)) 
        index = range(len(E_Emean))
        HistogramData_df=pd.DataFrame(E_Emean, columns=[str(float(np.nanmean(Energies)))], index= index) 
        # HistogramData_df.to_csv(path + 'Energy_000.csv')
        #* Create histogram bins
        bins       = pd.cut(HistogramData_df.iloc[:,0], n_bins,  duplicates='drop',right=True,include_lowest=True)
        categories = bins.drop_duplicates(keep='first').cat.categories
        hist_count,bins_count = np.histogram(HistogramData_df.iloc[:,0], 100,density=False)
        width_count = np.diff(bins_count)
        left_l  = [bins_count[i] for i in range(len(bins_count)-1)]
        right_l = [bins_count[i] for i in range(1,len(bins_count))]
        categories = pd.IntervalIndex.from_arrays(left_l,right_l) 
        #* Normalization of histogram 
        normalizacion = np.sum(hist_count*width_count)
        counts = hist_count/normalizacion
        Basis_df = pd.DataFrame()
        Basis_df['Bins'] = categories
        Basis_df['Freq'] = counts
        #* Plot histogram
        #? Global plot format ---------------------------------------------
        # mpl.rcParams["font.family"] = "monospace"
        # mpl.rcParams['axes.titlesize'] = 15
        # plt.rcParams['hatch.linewidth'] = 0.7
        # plt.rcParams['axes.linewidth'] = 0.5
        # plt.style.use('tableau-colorblind10') 
        # plt.tick_params(axis='both',direction='inout',length=6,width=0.5,labelsize=11,which='major', top=False, right=False)
        #?--------------------------------------------------------------------- 
        plt.hist(HistogramData_df.iloc[:,0],bins=n_bins)
        plt.xlabel('$E_0-\langle E_0\\rangle$', size=12)
        plt.ylabel('$\\rho[E_0-\langle E_0\\rangle]$', size=12)
        plt.tight_layout()
        if Part == 0 or Part == False:
            name = str(Temp) + 'K_Forward_A&B_histogram' if Direction == True else str(Temp) + 'K_Backward_A&B_histogram'
        elif Part == 1 or Part == True:
            name = str(Temp) + 'K_Forward_B&C_histogram' if Direction == True else str(Temp) + 'K_Backward_B&C_histogram'
        name = name + '.pdf'
        plt.savefig(FigurePath / name) 
        plt.clf()
        plt.cla()
        plt.close()
        
        return E0mean, Basis_df, categories

    def DoEnsembles(Energydf:list|ArrayLike,Trajectories:ArrayLike|dict,Interfaces:list) -> tuple[dict,dict,list,dict]:
        '''
        Assings the initial probability to the paths (or trajectories) of the input argument.

        Parameters
        ----------
        Energydf: list or Array_like
                Contains the histogram information: average energy, all energy values of the histogram and the categories (or bins). 
        Trajectories: dict or Array_like
                Dictionary with the information of the selected paths.
        Interfaces: list
                Interfaces between stable states of the process.

        Returns
        -------
        dict_ensembles:   dict
        Ensemble_array:   dict
        Zs:               list
        ProbIDPlot_array: dict
        All dict objects contain the following information: ['Cycle', 'L_max','Length','Energy','Probability']
        '''

        if isinstance(Trajectories,np.ndarray):
            if Trajectories.ndim > 2:
                Trajectories = {k:Trajectories[k] for k in Trajectories.ndim}
            else: 
                Trajectories = {0:Trajectories}

        df = Energydf
        Merged_dictionary = defaultdict(list)
        for i,j in enumerate(Interfaces):
            for fdat in Trajectories.keys():
                condition = np.where(Trajectories[fdat][:,1] > j) 
                Merged_dictionary[i].append(Trajectories[fdat][condition])
        
        #* Merge the arrays of an ensemble
        Zs = [] #? Normalization constants
        Zs.append(df['Freq'].sum())  
        dict_ensembles   = {}
        Ensemble_array   = {}
        ProbIDPlot_array = {}
        for i in Merged_dictionary:
            Complete_ensemble_i = np.vstack(Merged_dictionary[i])
            cnorm = sum(Complete_ensemble_i[:,4])
            Zs.append(cnorm)
            Complete_ensemble_i[:,4] = Complete_ensemble_i[:,4]/cnorm
            ProbIDPlot_array_i = Complete_ensemble_i
            Complete_ensemble_i =  Complete_ensemble_i[Complete_ensemble_i[:,1].argsort()]
            ensemble_df = pd.DataFrame(Complete_ensemble_i, columns=['Cycle', 'L_max','Length','Energy','Probability'])
            b = [tuple(x) for x in Complete_ensemble_i]
            if len(ensemble_df) > 0:
                dict_ensembles['Ensemble_'+str(i)] = b
                Ensemble_array[i] = Complete_ensemble_i
                ProbIDPlot_array[i] = ProbIDPlot_array_i

        return dict_ensembles, Ensemble_array, Zs, ProbIDPlot_array

    def TrajectoryInformationBasis2(Data:list,Temperature:int,Natoms:int) -> ArrayLike:
        '''
        Calculates the energies and initial probabilities of accepted paths on passed file.

        Parameters
        ----------
        Data: list
                In this order: file name, average energy, basis energy dataframe, histogram categories (or bins).
        Temperature: int or float
                Temperature of the system.
        Natoms: int
                Number of atoms in the system.
        
        Returns
        -------
        data_array: ArrayLike
                Array with all information of selected paths.
                On each row: cycle, o_parameter, length, energy, initial_probability
        
        See Also
        --------
        DirecotryZeroPaths function
        '''
        
        fname = Data[0]
        Histdata = Data[1]
        hist_bins = Data[2]
        
        temp= Temperature
        k = 8.617333262e-5
        beta = 1/(k*temp)
        dict_files = {}
        Cycle, EV, Lambdas, Lengths, Probability = [], [], [], [], []
        name = fname.split(os.path.sep)[-1]

        E0_mean = Histdata[0]
        df      = Histdata[1]
        cats    = Histdata[2] #? categories

        lines_efiles = open(fname,'r').readlines()
        Name = os.path.split(fname)[1]
        for i in range(len(lines_efiles)):
            if 'ACC, move: (\'sh' in lines_efiles[i] and i < len(lines_efiles) -1:
                vals = lines_efiles[i].split()
                cycleNum = int(vals[2].replace(',', ''))
                Cycle.append(cycleNum)
                if lines_efiles[i+2].lstrip().startswith('0') and len(lines_efiles[i+2].split()) == 3:
                    vals_d = lines_efiles[i+2].split()
                    Kinetic = float(vals_d[1])
                    Potential = float(vals_d[2])
                    Energy =  Potential + Kinetic - E0_mean
                    EV.append(Energy)
                elif lines_efiles[i+2].lstrip().startswith('0') and len(lines_efiles[i+2].split()) > 3:
                    vals_d = lines_efiles[i+2].split()
                    Enthalpy = float(vals_d[3])
                    Volume = float(vals_d[4])
                    if Enthalpy == 'nan': print('Warning: NaN value found.') 
                    Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) - E0_mean
                    EV.append(Energy)  #np.abs(Energy))
        fnamep = fname.replace('energy_','pathensemble_')
        lines_pfiles = open(fnamep,'r').readlines()
        for j in range(len(lines_pfiles)):
            if 'ACC sh' in lines_pfiles[j]:
                paths = lines_pfiles[j].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                Lambdas.append(l_max) 
                Lengths.append(lent)
        for i in EV:
            ce = cats.contains(i)  
            if not any(ce) == True:
                if    i < cats[0].left: location = np.array(hist_bins*[False]); location[0] = True 
                elif  i > cats[-1].right:location = np.array(hist_bins*[False]); location[-1] = True
                prob = df['Freq'][location]*cats.length[location]
            else: 
                prob = df['Freq'][ce]*cats.length[ce]
            Probability.append(prob.values[0])
        #* Create array of the selected data 
        #? cycle, o_parameter, length, energy, initial_probability
        data = list(zip(Cycle,Lambdas,Lengths,EV,Probability))
        data_array = np.array(data)
        key = str(name.strip('energy_.txt'))
        # dict_files[key] = data_array
        
        return data_array

    def ReweightedProbability(Interfaces:list,Ensembles:dict,Weights:list) -> tuple[ArrayLike,float]:
        '''
        Returns the reweighted probability for all accepted paths of the simulation. 

        Parameters
        ----------
        Interfaces: list
                Original interfaces between staable states.
        Ensembles: dict
                Ensembles of accepted paths.
        Weights: list
                Probability weights.

        Returns
        -------
        Enses: ArrayLike
                Array with reweighted probability for each accepted path. Maximum order parameter used as
                identifier.
        l_avrg_plus: float
                Average length of paths in ensemble 0
        '''
        #* Reweighted probabilities
        # The first element of the Ensemble_array array contains all the accepted paths, as all  
        # have lambda_max > first_interface. The function iterates over those data points
        # and creates a list with the weighted probabilities for each path on all the corresponding 
        # ensembles it crosses. The list elements are summed and appended to PathsReweighted. This
        # list has the property of len(PathsReweighted) == len(Ensemble_array[0]). Moreover, the order
        # of the paths probabilities are naturally the same as in Ensemble_array[0]
        
        a = Ensembles[0]
        #? cycle, o_parameter, length, energy, initial_probability
        l_avrg_plus = np.average(a[:,2])
        PathsReweighted, LambdasofPaths = [], []
        for i in a[:,1]:
            proba = 0
            hm = []
            for j in range(len(Ensembles.keys())-1):
                #* Find if value is in ensemble
                condition = np.where(Ensembles[j][:,1] == i) 
                dat_i = Ensembles[j][condition]
                if np.shape(condition)[1] >= 1:
                    #* Take probability and g-selector (bin) to make W*g*P_A
                    lamb0 = dat_i[0,1]
                    prob = dat_i[0,4]
                    if lamb0 >= Interfaces[-1]:
                        bin = 9
                    else:
                        bin = np.digitize(dat_i[0,1],Interfaces, right=True)
                    proba += Weights[bin-1]*prob  
                    # if proba == 0:
                    #     print('Lambda:',lamb0,'\n','Pinit:',prob)
                    hm.append(Weights[bin-1]*prob) 
                if j == 0: LambdasofPaths.append(dat_i[0,1]) 
            #* Reweighted probability 
            PathsReweighted.append(sum(hm))
        
        # if np.abs(sum(PathsReweighted)-1) >= 0.001: {print('-- Status: Error. sum(RewProb) > 1 --'), exit()}
        Enses = np.array(list(zip(LambdasofPaths,PathsReweighted)))
        #? Rprobability -> (l_max,Rprob) 
        #?['Rprobability', 'lavrg_plus'] 
        return Enses, l_avrg_plus

    def CombinedNormalization(Ensembles_paths:ArrayLike,Starting_basis:ArrayLike) -> ArrayLike:
        '''
        Combines the basis paths with the ones that leave the stable state and on the ensembles.

        Parameters
        ----------
        Ensembles_paths: ArrayLike
                Path that leave the basis. Array of size N x 2, with N the number of accepted paths. The
                second column must be the reweighted probability.
        Starting_basis: ArrayLike
                Paths on the basis. Array of size M x 2, with M the number of accepted paths on the stable
                state. The second column must the normalized probability.
                        
        Returns
        -------
        Allpaths: ArrayLike
                Array of size (M+N) x 2. Contains all paths with its corresponding probability.
        
        See Also
        --------
        PathsEnsemble function
        DirectoryZeroPaths function
        '''
        Allpaths = np.concatenate((Ensembles_paths, Starting_basis), axis=0)
        Allpaths = Allpaths[Allpaths[:,0].argsort()]
        #? A renormalization is necessary, as probability should always add up to 1.
        Allpaths[:,1] /= sum(Allpaths[:,1])  

        return Allpaths

    def ProbabilityDensity(Allpaths:ArrayLike,CrossingPaths:ArrayLike,CrossingProb:float,InterfacesData:dict,StatesData:dict,LengthData:dict) -> ArrayLike|dict:
        '''
        Parameters
        ----------
        Allpaths: ArrayLike
                Array with all accepted paths. First column is the maximum order parameter as an identifier,
                second column is the reweighted probability
        CrossinPaths: ArrayLike
                Array with number of crossing times per order parameter for all accepted paths. First column
                has maximum order parameter as an identifier.
        CrossinProb: float
                Crossing probability to reach second stable state.
        InterfacesData: dict
                Dictionary with global information of the process. Keys arguments are of type:
                1:float, 2:float, 3:int, 3: bool, 4: float, 5:float, 6:int, 7: int, optional.
        StatesData: dict
                Dictionary with global information of state boundaries of the process, last key must be updated 
                if necessary. Key arguments are of type:
                1:float,2:float,3:float,4:float,5:bool, optional
        LengthData: dict
                Dictionary with 2 keys for the average length of pats in ensembles [0-] and [0+] (in that order)
                        
        Returns
        -------
        pDensity_values: list
                List with probability density data. In this order: rate constant, probability of process in 
                state A, probability of process in B

        See also
        --------
        probDen_and_Constants function
        '''
        
        # InterfacesData dictionary keys mus be a maximum of 7 keys: initial and last points in the order-parameter 
        # space, the number of new interfaces used to get the probability density, the direction of the process: forward(true) 
        # or backward(false); the average length of the paths in the [0-] and [0+] ensembles and the number of original interfaces. 
        # The last key is optional and has a default value of 10.

        # StatesData is a dictionary-type object with (maximum) five keys. Starting for the right-limit of the first 
        # part of the calculation and ending with a left-limit for the last part, an aditional key for the current part of process
        # analyzed. For a process with parts A, B and C, the dictionary will have 4 limit values, while for one with only A and B, 
        # it will have just 2. The last key of the dictionary, gives the part of the COMPLETE process that is being calculated: 
        # 0 corresponds for AB and 1, if no value is declared, it is assumed to be 0.
        
        OriginalInterfaces = InterfacesData['Ointerfaces'] if 'Ointerfaces' in InterfacesData.keys() else 10

        if len(Allpaths) == OriginalInterfaces:
            type = 'Original'
        else:
            type = 'Bootstrap'
        # --------------------------
        if   type == 'original':
            lavrg_plus = LengthData['lenmin']
            lavrg_minus = LengthData['lenplus']
            pDensity_values = RETIS.probDen_and_Constants(CrossingPaths=CrossingPaths,Allpaths=Allpaths,States=StatesData,
                                                    len_minus=lavrg_minus,len_plus=lavrg_plus,InterfacesData=InterfacesData,CrossProb=CrossingProb)
        elif type == 'Bootstrap':
            lavrg_plus = LengthData['lenmin']
            lavrg_minus = LengthData['lenplus']
            pDensity_values = {}
            for key in Allpaths.keys():
                pD_i = RETIS.probDen_and_Constants(CrossingPaths=CrossingPaths,Allpaths=Allpaths[key],States=StatesData,
                                            len_minus=lavrg_minus,len_plus=lavrg_plus,CrossProb=CrossingProb[key],InterfacesData=InterfacesData)
                pDensity_values[key] = pD_i
            pDensity_values = dict(sorted(pDensity_values.items()))
            flog.write('-- Bootstrap collection of probability densities created --\n')
            # duration = timedelta(seconds=time.perf_counter()-starttime)
            # print('Time: ', duration)
        
        return pDensity_values

    def DetailedBalance(C1:float|list,C2:float|list,P11:float|list,P12:float|list,P21:list,P22:list,Pd0:list|ArrayLike,Pd1:list|ArrayLike) -> ArrayLike|dict:
        '''
        Combines two density of states using the detailed balance condition.

        Parameters
        ----------
        C1: float or list
                Rate constant of forward process.
        C2: float or list
                Rate constant of backward process.
        P11: float or list
                Probability of forward process in state A. Area under the curve.
        P12: float or list
                Probability of forward process in state B. Area under the curve.
        P21: float or list
                Probability of backward process in state A. Area under the curve
        P22: float or list
                Probability of backward process in state B. Area under the curve. 
        Pd0: list or ArrayLike
                Probability density of forward process.
        Pd1: list or ArrayLike
                Probability density of backward process.

        Returns
        ----------
        pDensity: ArrayLike or dict
                Probability density of complete (forward + backward) process.
        C_constants: dict
                Dictionary with the constants of the detailed balance condition.
        '''
        
        global pDensity
        # pDensity = {}
        if isinstance(C1,float):
            C_constants = {'cA':[],'cB':[]}
            cA_num = C2*P22 - C1*P21
            cA_den = C1*(P11 - P21) - C2*(P12 - P22)
            cA = cA_num/cA_den
            cB = 1 - cA
            pDensity =  cA*np.array(Pd0) + cB*np.array(Pd1)
            C_constants['cA'] = cA
            C_constants['cB'] = cB
        elif isinstance(C1,list):
            C_constants = {'cA':[],'cB':[]}
            pDensity = {}
            for collection in range(len(C1)):
                cA_num = C2[collection]*P22[collection] - C1[collection]*P21[collection]
                cA_den = C1[collection]*(P11[collection] - P21[collection]) - C2[collection]*(P12[collection] - P22[collection])
                cA = cA_num/cA_den
                cB = 1 - cA
                pDensity[collection] =  cA*np.array(Pd0[collection]) + cB*np.array(Pd1[collection])
                C_constants['cA'].append(cA)
                C_constants['cB'].append(cB)
        return pDensity, C_constants

    def Main(Path:list,Direction:list,Temperature:int,Part:bool,Interfaces:list,AtNum:int,System_limits:dict,System_boundaries:dict,FigurePath:str) -> dict:
        '''
        Implements the RETIS functions in a loop with two iterations and calculates the probability density and
        corresponding constants for both directions of the process.
        
        Parameters
        ----------
        Path: list
                List of str with paths of the .txt files.
        Direction: list
                List of bool for process direction. Forward = True, Backward = False.
        Temperature= int
                Temperature (K units) of the system.
        Part: int, optional
                0 or 1. For a process divided in two parts, 0 (default value) corresponds to AB and 1 to BA.
        Interfaces: list
                List with forward and backward interfaces
        AtNum: int
                Number of atoms in system.
        System_limits: dict
                'In': float. Initial point of order parameter space.
                'Fn': float. Iinal point of order parameter space.
                'N': int. Number of order parameters to test.
        System_boundaries: dict
                Dictionary with boundaries of all states present in the transition. For a process divided in
                two parts, the dictionary will have 4 keys: 'A':float, 'Bl':float, 'Bh':float, 'C': float.
        FigurePath: str
                Location to save the figures created.
        Returns
        -------
        Process_data: dict
                Contains rate constants, probabilities of each process of being in both stable states and 
                probability densities.
        '''
        if Part == False:
            Part = 0
        elif Part == True:
            Part = 1
        Process_data = {}
        PIDplot      = {}
        ACFlagplot   = {}
        for i in range(len(Path)):
            path        = Path[i]
            interfaces  = Interfaces[i]
            direction   = Direction[i] 
            SystemState = [Part,direction]
            System_limits.update({'Forward':direction,'Ointerfaces':len(interfaces)})
            System_boundaries.update({'Part':Part})
            flog.write('============================================\n')
            flog.write('============================================\n')
            flog.write('\n')
            flog.write('____________________________________________\n')
            flog.write('\n')
            flog.write('             Forward direction.\n') if direction==True else flog.write('             Backward direction.\n')
            flog.write('____________________________________________\n')
            flog.write('\n')
            flog.flush()
            Paths_complete_info, Histograma, PathBank = RETIS.PathEnsemble(Path=path,Interfaces=interfaces,Temperature=Temperature,
                                                                Natoms=AtNum,FigurePath=FigurePath,State=SystemState)
            flog.write('============================================\n')
            flog.write('Starting creation of weights and extracting paths of basis \n')
            Ws_i        = RETIS.Weights(Z_values=Paths_complete_info[2],Prints=False)
            starttime   = time.perf_counter()
            Basis_paths = RETIS.DirectoryZeroPaths(Path=path,Temperature=Temperature,Histograma=Histograma,NumberAtoms=AtNum)
            #* ========================================================
            #? Crossing probability plot
            RETIS.CrossingProbabilityPlot(DictEnsembles=Paths_complete_info[0],Parameters=interfaces,Direction=direction,Part=Part,
                                        Temp=Temperature,Weight=Ws_i,PathFig=FigurePath)
            #* ========================================================
            #? Probability per path plot
            plot_probabilities = RETIS.ProbabilitiesID_Plot(Path=path,Interfaces=interfaces,Ensembles=Paths_complete_info[3],Temperature=Temperature,
                                                Histograma=Histograma,Weights=Ws_i,Natoms=AtNum)
            PIDplot[i]         = plot_probabilities 
            #* ========================================================
            duration           = timedelta(seconds=time.perf_counter()-starttime)
            flog.write('-- Basis paths extracted --\n')
            flog.write('   Time : ' + str(duration) + '\n')
            flog.write('Total # of paths : ' + str(len(Basis_paths[0])+len(PathBank)) + '\n')
            flog.write('============================================\n')
            flog.flush()
            flog.write('Starting crossing probability calculation\n')
            starttime                     = time.perf_counter()
            CrossingProb, SeparatedValues = RETIS.CrossingProbability(Ensembles=Paths_complete_info[1],Interfaces=interfaces,Weights=Ws_i,PerEnsemble=False)
            duration                      = timedelta(seconds=time.perf_counter()-starttime)
            flog.write('-- Crossing probabilities calculated --\n')
            flog.write('   Time : ' + str(duration) + '\n')
            flog.write('============================================\n')
            flog.flush()
            flog.write('Starting reweighted probability calculation\n')
            starttime     = time.perf_counter()
            Rwprobability =  RETIS.ReweightedProbability(Interfaces=interfaces,Ensembles=Paths_complete_info[1],Weights=Ws_i)
            duration      = timedelta(seconds=time.perf_counter()-starttime)
            flog.write('-- Reweighted probability calculated --\n')
            flog.write('   Time : ' + str(duration) + '\n')
            flog.write('============================================\n')
            flog.flush()
            flog.write('Starting probability density calculation\n')
            Cross_times_lambdas = RETIS.CrossingTimesLambda(Path=path,InterfacesData=System_limits)
            Allpaths            = RETIS.CombinedNormalization(Ensembles_paths=Rwprobability[0],Starting_basis=Basis_paths[0])
            #* ========================================================
            #? Autocorrelation plot
            flog.write('============================================')
            flog.flush()
            # Allpaths[:,1] = [np.nan_to_num(x) if np.isnan(x) else float(x) for x in Allpaths[:,1]]
            flog.write('------------------\n')
            flog.write('Calculating auto-correlation function (ACF)\n')
            # !!!!!!! ACF -> ACF_updated
            ACF, Percentile, Decorrelated_paths = RETIS.ACF_updated(Path=path,Histograma=Histograma,Temperature=Tempt,Natoms=N,State=SystemState,
                                                            Probabilities=Allpaths)
            ACFlagplot[i]                       = [ACF,Percentile]
            #* ========================================================
            #? Rate constant p/path plot
            Decorrelated_pbasis = np.array(Decorrelated_paths[0])[:,0]
            Bpaths_info = [Basis_paths[2][Basis_paths[2][:, 1] == row][0] for row in Decorrelated_pbasis]
            Bpaths_info = np.array(Bpaths_info)
            Lavrg_neg_avrg = np.mean(Bpaths_info[:,2])
            New_path_bank = np.concatenate((Bpaths_info,Decorrelated_paths[1]),axis=0)
            New_allpaths_probs = New_path_bank[:, [1, -1]]
            CrossingProbs_with_basis = RETIS.Rcte_per_Path(Histogramdf=Histograma[1],Trajectories=New_path_bank,Interfaces=interfaces,State=SystemState,
                                            Temperature=Temperature,Lavrg_neg=Lavrg_neg_avrg,Probabilities=New_allpaths_probs,Plot=True)
            # CrossingProbs_wo_basis   = RETIS.Rcte_per_Path(Histogramdf=Histograma[1],Trajectories=Decorrelated_paths[1],Interfaces=interfaces,State=SystemState,
            #                                 Temperature=Temperature,Lavrg_neg=Lavrg_neg_avrg,Probabilities=New_allpaths_probs)
            # !!!!!!!!!!!!!!!!!!!!!!!
            # TODO
            # * Check rate constant of RETIS.Rcte_per_Path
            # * Check rate constant of RETIS.ProbabilityDensity
            # !!!!!!!!!!!!!!!!!!!!!!!
            
            #* ========================================================
            #? Redo ensembles, weights, probabilities and DOS for uncorrelated paths
            flog.write('============================================\n')
            flog.flush()
            flog.write('Recalculating ensembles and probabilities with uncorrelated paths\n')
            Newbasis      = Decorrelated_paths[0]
            Newpaths      = Decorrelated_paths[1]
            starttime     = time.perf_counter()
            df_histograma = Histograma[1]
            categories    = Histograma[2]
            hist_bins     = 100
            for index,energy in enumerate(Newpaths[:,3]):
                ce = categories.contains(energy)  
                if not any(ce) == True:
                    location = 0
                    if    i < categories[0].left: location = np.array(hist_bins*[False]); location[0] = True 
                    elif  i > categories[-1].right:location = np.array(hist_bins*[False]); location[-1] = True
                    prob = df_histograma['Freq'][location]*categories.length[location]
                else: 
                    prob = df_histograma['Freq'][ce]*categories.length[ce]
                
                if isinstance(prob,np.floating):
                    Newpaths[index,4] = prob
                else:
                    Newpaths[index,4] = prob.values[0] 
            New_ensembles                 = RETIS.DoEnsembles(Energydf=Histograma[1],Trajectories=Newpaths,Interfaces=interfaces)
            Ws_i                          = RETIS.Weights(Z_values=New_ensembles[2],Prints=True)
            CrossingProb, SeparatedValues = RETIS.CrossingProbability(Ensembles=New_ensembles[1],Interfaces=interfaces,Weights=Ws_i,PerEnsemble=True)
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # ? Bootstrap CrossingProb to get average value and error
            probs_bootstrap =  np.array(Newpaths[:,4]/sum(Newpaths[:,4]))
            vd = np.array([[int(i),j] for i,j in enumerate(probs_bootstrap)])
            paths_groups =  RETIS.BootstrapCollections(vd)
            len(paths_groups.keys())
            new_ensembles_groups = [paths_groups[key][:,0] for key in paths_groups.keys()]
            Cross_final_list, Values_p_ensemble = [], []
            missing_groups = 0
            for la,new_i in enumerate(new_ensembles_groups):
                indeces                       = [int(i) for i in new_i]
                traj_i                        = Newpaths[indeces]
                Ensembles_i                   = RETIS.DoEnsembles(Energydf=Histograma[1],Trajectories=traj_i,Interfaces=interfaces)
                ws_i                          = RETIS.Weights(Z_values=Ensembles_i[2],Prints=False)
                Output_i = RETIS.CrossingProbability(Ensembles=Ensembles_i[1],Interfaces=interfaces,Weights=ws_i,PerEnsemble=True,Break_decision=True)
                if Output_i:
                    CrossingProb_i = Output_i[0] 
                    SeparatedValues_i = Output_i[1] 
                    Cross_final_list.append(CrossingProb_i)
                    Values_p_ensemble.append(SeparatedValues_i)
                if not Output_i:
                    missing_groups += 1
            if missing_groups > 0:
                flog.write('---------------------------------------------------------------\n')
                flog.write('WARNING: Invalid bootstrap groups found in CrossingProbability.\n')
                flog.write('  ' + str(missing_groups)+ ' groups removed.\n')
                flog.write('    attempting to recalculate.\n')
                flog.flush()
                fill_groups =  RETIS.BootstrapCollections(vd)
                new_ensembles_groups = [fill_groups[key][:,0] for key in fill_groups.keys()]
                for la,new_i in enumerate(new_ensembles_groups):
                    indeces                       = [int(i) for i in new_i]
                    traj_i                        = Newpaths[indeces]
                    Ensembles_i                   = RETIS.DoEnsembles(Energydf=Histograma[1],Trajectories=traj_i,Interfaces=interfaces)
                    ws_i                          = RETIS.Weights(Z_values=Ensembles_i[2],Prints=False)
                    Output_i = RETIS.CrossingProbability(Ensembles=Ensembles_i[1],Interfaces=interfaces,Weights=ws_i,PerEnsemble=True,Break_decision=True)
                    if Output_i:
                        CrossingProb_i = Output_i[0] 
                        SeparatedValues_i = Output_i[1] 
                        Cross_final_list.append(CrossingProb_i)
                        Values_p_ensemble.append(SeparatedValues_i)
                        if len(Cross_final_list) == len(paths_groups.keys()):
                            flog.write('    Group number has been succesfully completed.\n')
                            flog.write('---------------------------------------------------------------\n')
                            break
                    if not Output_i:
                        pass
            Values_p_ensemble = np.array(Values_p_ensemble)
            #. Average values .............................................................
            CrossingProb_final = np.mean(Cross_final_list)
            CrossProb_error    = np.std(Cross_final_list)/np.sqrt(len(Cross_final_list))
            Rows, Columns = Values_p_ensemble.shape
            # mean_cross_p_ensemble = [np.mean(Values_p_ensemble[:,i]) for i in range(Columns)]
            # sem_cross_p_ensemble = [np.std(Values_p_ensemble[:,i])/np.sqrt(Rows) for i in range(Columns)]
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            Rwprobability                 = RETIS.ReweightedProbability(Interfaces=interfaces,Ensembles=New_ensembles[1],Weights=Ws_i)
            Cross_times_lambdas           = RETIS.CrossingTimesLambda(Path=path,InterfacesData=System_limits)
            Allpaths                      = RETIS.CombinedNormalization(Ensembles_paths=Rwprobability[0],Starting_basis=Newbasis)
            CrossingProbabilitiesPlot.append(SeparatedValues)
            duration                      = timedelta(seconds=time.perf_counter()-starttime)
            flog.write('-- Uncorrelated reweigthed probability calculated --\n')
            flog.write('-- Basis and accepted paths merged --\n')
            flog.write('   New total number of paths: ' + str(len(Allpaths)) + '\n')
            flog.write('   Time : ' + str(duration) + '\n')
            flog.flush()
            # sum(map(len, dict_lengths.values())) #map function to iterate
            #* ========================================================
            starttime = time.perf_counter()
            flog.write('====\n')
            Lengths                                 = {'lenmin':Lavrg_neg_avrg,'lenplus':Rwprobability[1]}
            Bootstrap_RWpaths                       = RETIS.BootstrapCollections(Allpaths)
            pDensity_process                        = RETIS.ProbabilityDensity(Allpaths=Bootstrap_RWpaths,CrossingPaths=Cross_times_lambdas,CrossingProb=Cross_final_list,
                                                                                InterfacesData=System_limits,StatesData=System_boundaries,LengthData=Lengths) #? CrossingProb average or not?
            Process_data[str(i)+'_Rconstants']      = [pDensity_process[key][0] for key in range(len(pDensity_process))]
            Process_data[str(i)+'_ProbFirstState']  = [pDensity_process[key][1] for key in range(len(pDensity_process))]
            Process_data[str(i)+'_ProbSecondState'] = [pDensity_process[key][2] for key in range(len(pDensity_process))]
            Process_data[str(i)+'_ProbDensity']     = [pDensity_process[key][3] for key in range(len(pDensity_process))]
            Process_data[str(i)+'_Flux']            = [pDensity_process[key][4] for key in range(len(pDensity_process))]
            duration                                = timedelta(seconds=time.perf_counter()-starttime)
            name_part                               = 'forward' if Part == 0 else 'backward'
            crossing_prob_file      = "%0.4f" % CrossingProb if not RETIS.is_scientific_notation(CrossingProb) else "%0.2e" % CrossingProb
            flog.write('-- Probability density of ' + name_part +' process calculated --\n')
            flog.write('   Time : ' + str(duration) + '\n')
            flog.write('============================================\n')
            flog.write('Original dataset results\n')
            flog.write('Flux:                             ' + str(pDensity_process[0][4]) + '\n')
            flog.write('Crossing probability:             ' + str(crossing_prob_file) + '\n')
            flog.write('Rate constant:                    ' + str(pDensity_process[0][0])+ '\n')
            flog.write('Prob of process in first state:   ' + str(pDensity_process[0][1])+ '\n')
            flog.write('Prob of process in second state:  ' + str(Process_data[str(i)+'_ProbSecondState'][0]) + '\n')  #pDensity_process[0][2])
            # * Calculate the mean values and the errors
            avg_flux    = np.mean(Process_data[str(i)+'_Flux'])
            sem_flux    = np.std(Process_data[str(i)+'_Flux'])/np.sqrt(len(Process_data[str(i)+'_Flux']))
            avg_rcte    = np.mean(Process_data[str(i)+'_Rconstants'])
            sem_rcte    = np.std(Process_data[str(i)+'_Rconstants'])/np.sqrt(len(Process_data[str(i)+'_Rconstants']))
            avg_prob_a  = np.mean(Process_data[str(i)+'_ProbFirstState'])
            sem_prob_a  = np.std(Process_data[str(i)+'_ProbFirstState'])/np.sqrt(len(Process_data[str(i)+'_ProbFirstState'])) 
            avg_prob_b  = np.mean(Process_data[str(i)+'_ProbSecondState'])
            sem_prob_b  = np.std(Process_data[str(i)+'_ProbSecondState'])/np.sqrt(len(Process_data[str(i)+'_ProbSecondState']))
            # * File format for values
            flux_file               = "%0.4f" % avg_flux if not RETIS.is_scientific_notation(avg_flux) else "%0.2e" % avg_flux
            CrossingProb_final_file = "%0.4f" % CrossingProb_final if not RETIS.is_scientific_notation(CrossingProb_final) else "%0.2e" % CrossingProb_final
            avg_rcte_file =  "%0.4f" % avg_rcte if not RETIS.is_scientific_notation(avg_rcte) else "%0.2e" % avg_rcte
            avg_prob_a_file = "%0.4f" % avg_prob_a if not RETIS.is_scientific_notation(avg_prob_a) else "%0.2e" % avg_prob_a
            avg_prob_b_file = "%0.4f" % avg_prob_b if not RETIS.is_scientific_notation(avg_prob_b) else "%0.2e" % avg_prob_b
            sem_flux_file           = "%0.4f" % sem_flux if not RETIS.is_scientific_notation(sem_flux) else "%0.2e" % sem_flux
            sem_crossProb_file    = "%0.4f" % CrossProb_error if not RETIS.is_scientific_notation(CrossProb_error) else "%0.2e" % CrossProb_error
            sem_rcte_file = "%0.2e" % sem_rcte
            sem_prob_a_file = "%0.2e" % sem_prob_a
            sem_rprob_b_file = "%0.2e" % sem_prob_b
            # * Write to file
            datalog.write('Forward simulation\n') if direction==True else datalog.write('Backward simulation\n')
            datalog.write('Flux:                             ' + str(flux_file) + ' +/- ' + str(sem_flux_file) + '\n')
            datalog.write('Crossing probability:             ' + str(CrossingProb_final_file) + ' +/- ' + str(sem_crossProb_file) + '\n')
            datalog.write('Average rate constant             ' + str(avg_rcte_file) + " +/- " + str(sem_rcte_file) +'\n')
            datalog.write('Average probability of state A    ' + str(avg_prob_a_file) + " +/- " + str(sem_prob_a_file) + '\n')
            datalog.write('Average probability of state B    ' + str(avg_prob_b_file) + " +/- " + str(sem_rprob_b_file) + '\n')
            if direction==True:
                    datalog.write('-------------------------------------------------------\n') 
            flog.flush()
            datalog.flush()

            # plt.errorbar([1,2], [avg_rcte,5.21], yerr=[sem_rcte,1.48], fmt='o')
            # plt.axhline(y=5.21-1.48, color='r', linestyle='--')
            # plt.xticks([0,1,2,3],['','Rate constant','Vicente',''])
            # plt.xlim(0,3)
            # plt.show()
        #? ACF vs lag plot ------------------------------------------------- 
        for replica in range(len(Interfaces[0])):
            #* ######## Forward direction
            if replica in ACFlagplot[0][0]:
                Facf_i     = ACFlagplot[0][0][replica]
                Flow_p     = ACFlagplot[0][1][replica][0]
                Fhigh_p    = ACFlagplot[0][1][replica][1]
                fwd_xrange = range(1,len(Facf_i)+1)
                if not all(vals == 0 for vals in Facf_i):
                    plt.plot(fwd_xrange,Facf_i,'C0',label='Forward')
                    if isinstance(Flow_p, np.floating):
                        Flow_p  = len(Facf_i)*[Flow_p]
                        Fhigh_p = len(Facf_i)*[Fhigh_p]
                    x_range_f   = np.linspace(1,len(Facf_i)+1,len(Facf_i))
                    plt.fill_between(x_range_f,Flow_p,Fhigh_p, alpha=0.2,linewidth=0)#,facecolor='C0',edgecolor='C0')
            #* ######## Backward direction
            if replica in ACFlagplot[1][0]:
                Bacf_i     = ACFlagplot[1][0][replica]
                Blow_p     = ACFlagplot[1][1][replica][0]
                Bhigh_p    = ACFlagplot[1][1][replica][1]
                bwd_xrange = range(1,len(Bacf_i)+1)
                if not all(vals == 0 for vals in Bacf_i):
                    plt.plot(bwd_xrange,Bacf_i,color='C1',label='Backward')
                    if isinstance(Blow_p, np.floating):
                        Blow_p  = len(Bacf_i)*[Blow_p]
                        Bhigh_p = len(Bacf_i)*[Bhigh_p]
                    x_range_b   = np.linspace(1,len(Bacf_i)+1,len(Blow_p))
                    plt.fill_between(x_range_b,Blow_p,Bhigh_p, alpha=0.2,facecolor='C1',edgecolor='C1',linewidth=0)
            plt.xlim(1,max([len(Facf_i),len(Bacf_i)]))
            plt.xlabel('lag')

            plt.ylim(-1,1)
            plt.ylabel('ACF(lag)')
            
            plt.legend(title='Direction')
            plt.tight_layout()
            if Part == 0:
                name = str(Temperature) + 'K_ACF_Directory'+str(replica)+'_A&B_process.pdf' 
            elif Part == 1:
                name = str(Temperature) + 'K_ACF_Directory'+str(replica)+'_B&C_process.pdf' 
            name = 'ACF/' + name 
            plt.savefig(figures_path/name)
            plt.clf()
            plt.cla()
            plt.close()    
        #?--------------------------------------------------------------------- 
        #? Prob vs ID plot ------------------------------------------------- 
        fwd_start = range(len(PIDplot[0]))
        bwd_start = range(len(PIDplot[0]),len(PIDplot[0])+len(PIDplot[1]))
        plt.plot(fwd_start,PIDplot[0], label='Forward')
        plt.plot(bwd_start,PIDplot[1],'r',label='Backward',)
        plt.xlabel('Path ID')
        plt.ylabel('P[x]')
        #?-------------------------------------------------------------------
        max_x = len(PIDplot[0])+len(PIDplot[1])
        max_y = max([max(PIDplot[0]),max(PIDplot[1])])
        plt.xlim(0,max_x+1)
        plt.ylim(0,max_y*1.1)
        plt.legend(framealpha=0.8,edgecolor='grey')
        #?--------------------------------------------------------------------- 
        if Part == 0:
            name = str(Temperature) + 'K_ProbabilityperID_A&B_process' 
        elif Part == 1:
            name = str(Temperature) + 'K_ProbabilityperID_B&C_process' 
        name = name + '.pdf'
        plt.tight_layout()
        plt.savefig(FigurePath / name) 
        plt.clf()
        plt.cla()
        plt.close()
        #!
        #?--------------------------------------------------------------------- 
        #? Density of states plot ---------------------------------------------
        PD0_1           = Process_data['0_ProbDensity'][0]
        PD1_1           = Process_data['1_ProbDensity'][0]
        Interfaces_plot = np.linspace(system_l['In'],system_l['Fn'],system_l['N']) 
        l1max           = Interfaces_plot[max(enumerate(PD0_1),key=lambda x: x[1])[0]]
        l2max           = Interfaces_plot[max(enumerate(PD1_1),key=lambda x: x[1])[0]]
        # tot_density = PD0_1 + PD1_1
        plt.plot(Interfaces_plot,PD0_1, label='AB. $\\rho_{max}$ at $\lambda$ = '+str(round(l1max, 3)))
        plt.plot(Interfaces_plot,PD1_1, label='BA. $\\rho_{max}$ at $\lambda$ = '+str(round(l2max,3)))
        
        state2 = np.linspace(0.2,0.3)
        plt.fill_betweenx(PD1_1,0.2,0.3,alpha=1,hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0)
        # plt.plot(Interfaces_plot,tot_density, label='AB + BA')
        if Part == 0:
            name = str(Temperature) + 'K_DensityofStates_A&B_process' 
        elif Part == 1:
            name = str(Temperature) + 'K_DensityofStates_B&C_process' 
        name = name + '.pdf'

        plt.xlim(system_l['In'],system_l['Fn'])
        plt.xlabel('Order parameter')

        plt.ylim(0,max([max(PD0_1),max(PD1_1)])*1.1)
        plt.ylabel('DOS')

        plt.legend()
        plt.tight_layout()
        plt.savefig(FigurePath / name)

        plt.clf()
        plt.cla()
        plt.close()

        if 'FilePath' in Input_data.keys():
            file_path = Input_data['FilePath']
            with open(file_path/'density_forward.npy', 'wb') as f: np.save(f, PD0_1); f.close()
            with open(file_path/'density_return.npy', 'wb') as f: np.save(f, PD1_1); f.close()
        #!

        return Process_data

    def getFreeEnergy(DensityData:list|dict,**kwargs) -> ArrayLike:
        '''
        Calculates the free energy of the transition.

        Parameters
        ----------
        DensityData: list or dict
                Probability density of entire process. Required to use RETIS.DetailedBalance before to 
                combine the two forward and backward densities.
                For transitions divided in two processes, the probability density passed should be the 
                result of combining process 1 (AB + BA) with process 2 (BC + CB).
        Rescale: True or false
                Rescales free energy respect to minimum value. Optional parameter. Default True
        Returns
        -------
        Free_energy: ArrayLike
                Free energy of the system
        
        See also
        --------
        DetailedBalance function

        '''
        Rescale = kwargs.get('Rescale', True)
        Free_energy = []
        if isinstance(DensityData,list) or isinstance(DensityData, np.ndarray):
            Free_energy  = -np.log(DensityData)
            G_lim        = np.nan_to_num(Free_energy,nan=0.0,posinf=0.0,neginf=0.0)
            if Rescale:
                Free_energy -= min(G_lim)
        elif isinstance(DensityData,dict):
            Free_energy  = []
            for collection in DensityData.keys():
                Fenergy  = -np.log(DensityData[collection])
                G_lim    = np.nan_to_num(Fenergy,nan=0.0,posinf=0.0,neginf=0.0)
                if Rescale:
                    Fenergy -= min(G_lim) 
                Free_energy.append(Fenergy)
            Free_energy  = np.array(Free_energy)

        return Free_energy

    def probDen_and_Constants(CrossingPaths:ArrayLike,Allpaths:ArrayLike,States:dict,len_minus:float,len_plus:float,CrossProb:float,InterfacesData:dict) -> tuple[float,float,float,ArrayLike]:
        '''
        Parameters
        ----------
        CrossingPaths: ArrayLike
                Array with number of crossing times per order parameter for all accepted paths. First column
                has maximum order parameter as an identifier.
        Allpaths: ArrayLike
                Array with all accepted paths. First column is the maximum order parameter as an identifier,
                second column is the reweighted probability
        States: dict
                Dictionary with global information of state boundaries of the process, last key must be updated 
                if necessary. Key arguments are of type:
                1:float,2:float,3:float,4:float,5:bool, optional
        len_min: float
                Average lenght in region [0-]
        len_plus: float
                Average lenght in region [0+]
        CrossProb: float
                Crossing probability to reach second stable state.
        InterfacesData: dict
                Dictionary with global information of the process. Keys arguments are of type:
                1:float, 2:float, 3:int, 3: bool, 4: float, 5:float, 6:int, 7: int, optional.
        
        Returns
        -------
        Rconstant: float
                Rate constant of process.
        p_pro_in_A: float
                Area under the curve. Probability of process in stable state A.
        p_pro_in_B: float
                Area under the curve inside state B, probability of process in B
        pDensity: ArrayLike
                Probability density of process.
        '''
        Firstpoint         = InterfacesData['In'] if 'In' in InterfacesData.keys() else 0
        Lastpoint          = InterfacesData['Fn']
        NumberofInterfaces = InterfacesData['N'] if 'N' in InterfacesData.keys() else 1000
        Direction          = InterfacesData['Forward']

        l_avrg_plus        = len_minus
        l_avrg_minus       = len_plus
        
        # Iterate over all accepted paths and not the CrossingPaths array becase the former was created with the 
        # replacement condition for rejected paths, while the latter only contains the information for the accepted.
        # This also accounts for the improbable case of 100% accepted paths. In that case len(Allpaths) == len(CrossingPaths) 
        
        Prob_densities     = []
        Only_progressionP  = Allpaths[:,0]
        Only_probabilities = Allpaths[:,1]
        for number,l_max in enumerate(Only_progressionP):
            index          = np.abs(CrossingPaths[:,0] -l_max).argmin()
            density_i      = CrossingPaths[index,1:]*Only_probabilities[number]
            Prob_densities.append(density_i)
        
        #* Probability density of the process
        #? Complete array for each lambda of the test
        Prob_densities       = np.array(Prob_densities)
        #? Final density
        pDensity             = [np.sum(Prob_densities[:,x]) for x in range(len(Prob_densities[0]))] 
        #? Normalization
        interfaces, dx       = np.linspace(Firstpoint,Lastpoint,NumberofInterfaces, retstep=True)
        Densitynormalization = np.trapz(pDensity,dx=dx)
        pDensity            /= Densitynormalization  
        pDensity             = pDensity[::-1] if Direction == False else pDensity 
        #* Flux
        # flux                 = Unit_conversion/(Input_data['Retis_Cycle']*Input_data['Timestep']*(l_avrg_minus + l_avrg_plus))
        flux                 = 1/(Input_data['Timestep']*(l_avrg_minus + l_avrg_plus))
        
        # * Select elements inside initial (A) and final (B) states, and area under the pDensity curve
        # Get index of the border interface of states A (B) and B (C). Then select elements of the probability density 
        # within those states.
        stateA_boundary     = States['A']
        stateB_boundarylow  = States['Bl']
        stateB_boundaryhigh = States['Bh'] if 'Bh' in States.keys() else 0.5
        stateC_boundary     = States['C'] if 'C' in States.keys() else 1
        Part                = States['Part'] if 'Part' in States.keys() else 0

        conditione_A  = np.where(interfaces == stateA_boundary)
        conditione_Bi = np.where(interfaces == stateB_boundarylow)
        conditione_Bf = np.where(interfaces == stateB_boundaryhigh)
        conditione_C  = np.where(interfaces == stateC_boundary)

        t_index_A  = conditione_A[0][0] if len(conditione_A[0]) > 0 else np.abs(interfaces -stateA_boundary).argmin()
        t_index_Bi = conditione_Bi[0][0] if len(conditione_Bi[0]) > 0 else np.abs(interfaces - stateB_boundarylow).argmin()
        t_index_Bf = conditione_Bf[0][0] if len(conditione_Bf[0]) > 0 else np.abs(interfaces - stateB_boundaryhigh).argmin()
        t_index_C  = conditione_C[0][0] if len(conditione_C[0]) > 0 else np.abs(interfaces - stateC_boundary).argmin()
        if Part == 0:  
            pa  = pDensity[:t_index_A+1]
            pab = pDensity[t_index_Bi:t_index_Bf+1]
        else:
            pa  = pDensity[t_index_Bi:t_index_Bf+1]
            pab = pDensity[t_index_C:]
        
        #* Rate constant
        Rconstant  = CrossProb*flux    
        #* Areas under the curve    
        p_pro_in_A = np.trapz(pa, dx=dx)   
        p_pro_in_B = np.trapz(pab, dx=dx) 

        return Rconstant, p_pro_in_A, p_pro_in_B, pDensity, flux
    
    def ReadInputFile(path:str) -> dict:
        '''
        Parameters
        ----------
        Path: string
                Location of input file

        Returns
        -------
        SystemInput_data: dict
                    Dictionary with the information of the input file
        '''

        def InputValue(line:str)-> str|float:
            Val = line.split()[-1]
            if './' in Val: 
                Val = Val.strip("./").replace("'","")
                Val = path / Val
                # Val = Val.replace('./',path).replace("'","")
            elif '/' in Val and '.' not in Val:
                Val = Val.replace("'","")
            elif any(x.isdigit() for x in Val) and '/' not in Val:  
                if '.' in Val: Val = float(Val)
                else:          Val = int(Val)
            else:
                Val = Val.replace("'","")
            
            return Val

        #? Find the input file and read it 
        input_file  = [str(f) for f in os.listdir(path) if '.in' in f or 'in.' in f]
        input_file  = input_file[0]
        in_file     = path / input_file
        lines_input = open(in_file,'r').readlines()
        
        #? Check type of process 
        SystemInput_data = {}
        Test_1 = any('ProcessBC' in x for x in lines_input)
        if Test_1 == True:
            Test_2 = any(x.startswith('#ProcessBC') for x in lines_input)
            Ptype  = 'Half' if Test_1==Test_2 else 'Complete'
        else: Ptype = 'Half'
        SystemInput_data['Ptype'] = Ptype

        #? Create dictionary to store parameters 
        for nl,line in enumerate(lines_input):
            if '=' in line and not line.startswith('#'):
                key                    = line.split()[0]
                SystemInput_data[key]  = InputValue(lines_input[nl])
        
        if any(SystemInput_data['OutFiles'] == x for x in ['yes','Yes','YES']):
            if not pathlib.Path(path / 'OutFiles').exists():
                subprocess.run(["mkdir",path /'OutFiles/'])
            SystemInput_data['FilePath'] = path / 'OutFiles/'
        
        if SystemInput_data['Figures'] == '.':
            path_fig                    = path / 'Figures/'
            SystemInput_data['Figures'] = path_fig
            if not pathlib.Path(path / 'Figures').exists():
                subprocess.run(["mkdir",path_fig])
        
        if 'PlotType' not in SystemInput_data.keys():
            SystemInput_data['PlotType'] = 'Marker'
        
        if 'StableStates' not in SystemInput_data.keys():
            SystemInput_data['StableStates'] = 'False'
        
        if 'Timestep' not in SystemInput_data.keys():
            SystemInput_data['Timestep'] = 0.001
        
        if 'Retis_Cycle' not in SystemInput_data.keys():
            SystemInput_data['Retis_Cycle'] = 1000

        if 'Units' not in SystemInput_data.keys():
            SystemInput_data['Units'] = 'ns'

        return SystemInput_data

    def ACF2(Path:str,Temperature:int,Histograma:tuple,Natoms:int,State:list,Probabilities:ArrayLike,**kwargs)-> bool:
        '''
        Calculates the auto-correlation function

        Parameters
        ----------
        Path: str
                Path to energy files. 
        Temperature: int
                Temperature of the system.
        Histograma: tuple
                Contains the information of the energy basis histogram:
                Histograma[0] = E0_mean
                Histograma[1] = Energy values
                Histograma[2] = categories (or bins)
        Natoms: int 
                Number of atoms in the system.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)
        Probabilities: ArrayLike
                Array of dimension N x 2, with N the number of total accepted paths. First column is the order parameter of the
                path, second column is the reweighted probability.
        Confidence: int
                Optional. Confidence interval of the result, default value: 0.95
        ConfidencePts: int
                Optional. Number of points inside confidence interval for accepted LAG, default value: 2
        
        Returns
        -------
        ACF_dict: dictionary
            Dictionary with the ACF p/lag of every replica.
        Percentile_dict: dictionary
            Dictionary with the percentile calculations at given confidence interval. Each key contains two lists for lower and upper percentile. 
        New_path_selection: ArrayLike
            Array with paths selected every lag-value to reduce correlation.

        '''
        def compute_ACF(DataList):
            ACF = []
            Move_number = len(DataList)
            lag_range = range(1,Move_number)
            Nvar = Move_number*np.var(DataList)
            mean_i = np.mean(DataList)
            for step in lag_range:
                replica_i = DataList[:-step] - mean_i
                replica_istep = DataList[step:] - mean_i
                acf = np.dot(replica_i,replica_istep) / Nvar
                ACF.append(acf)
            
            return ACF

        # ############################################################################
        Confidence_interval = kwargs.get('Confidence',0.95)
        Confidence_points   = kwargs.get('ConfidencePts',2)
        Part = State[0] 
        Direction = State[1] 
        #? Read files
        Fnames = [str(f) for f in os.listdir(Path) if f.startswith('energy_')]
        Fnames = natsorted(Fnames)

        Fnames = [Path+name for name in Fnames]
        Restart_times = len([filename for filename in os.listdir(Path) if filename.startswith("order_0_")])
        temp = Temperature
        # 
        hist_bins = 100
        file_num = int(len(Fnames)/Restart_times) if Restart_times != 0 else int(len(Fnames))
        # 
        key_list = list(range(file_num)) 
        dict_lengths = {k:[] for k in key_list}
        mean_lengths = []
        if Restart_times != 0: 
            starttime = time.perf_counter()
            for f_number in range(file_num):
                #? Group files by replica directory 
                replica_files = [file for file in Fnames if '_'+str(f_number)+ '_' in file] 
                EnergyFiles = list(zip(replica_files,len(replica_files)*[Histograma],len(replica_files)*[hist_bins]))
                for i in range(len(replica_files)):
                    #? cycle, o_parameter, length, energy, initial_probability
                    test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Natoms=Natoms,Prints=False,)
                    #? Only lenghts are required for ACF
                    if len(test) != 0: 
                        # test = test[:,1:3]
                        dict_lengths[f_number].append(test) 
                dict_lengths[f_number] = np.concatenate(dict_lengths[f_number])
                mean_lengths.append(np.mean(dict_lengths[f_number]))
        elif Restart_times == 0:
            starttime = time.perf_counter()
            EnergyFiles = list(zip(Fnames,len(Fnames)*[Histograma],len(Fnames)*[hist_bins]))
            for i in range(len(Fnames)):
                test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Prints=False,Natoms=Natoms)
                dict_lengths[i] = test #[:,1:3]

        Lenmax = 0
        ACFmin  = 0
        ACFmax  = 0
        ACF_dict = {}
        Percentile_dict = {}
        Uncorrelated_paths, Uncorrelated_basis = [], []
        flog.write('  - lag for ' + str(Confidence_points) + ' points inside confidence interval\n')
        flog.write('  - NA: not available lag. All matching reweighted\n')
        flog.write('        probabilities equal to zero\n')
        flog.write('===\n')
        flog.write('              lag \n')
        flog.write('  --------- + ----\n')
        for replica in dict_lengths.items():
            Orders_replica = replica[1][:,1]
            Lengths_replica = replica[1][:,2]
            #? The first 0-index gives thre rows where condition == True
            #? The second 0-index picks any of the found values of the np.where since all values have the same probability, 
            #?     thus picking the first one is the same as picking the last or any other
            Probs = [Probabilities[np.where(Probabilities[:,0]==or_i)[0][0]][1] for or_i in Orders_replica]
            # Probs = np.array([np.nan_to_num(x) if np.isnan(x) else float(x) for x in Probs])
            if not all(val == 0 for val in Probs):
                Probs /= sum(Probs)
                Original_pack = [[i,j] for i,j in zip(Lengths_replica,Probs)]
                #? Create bootstrap groups 
                Lengths_groups = RETIS.BootstrapCollections(Original_pack)
                acf_dictionary = {k[0]:compute_ACF(k[1][:,0]) for k in Lengths_groups.items()}
                acf_array = np.array(list(acf_dictionary.values()))
                ACF_original = acf_dictionary[0]
                
                #? Calculate the confidence interval using percentiles of bootstrap values
                lower_percentile = (1.0 - Confidence_interval) / 2
                upper_percentile = 1 - lower_percentile
                ci_values = np.percentile(acf_array, [lower_percentile * 100, upper_percentile * 100], axis=0)

                #? Add replica ACF to plot
                Move_number = len(replica[1])
                lag_range = range(1,Move_number)
                plt.plot(lag_range,ACF_original,linestyle='dashed',marker='^',fillstyle='none',label=replica[0])
            
                if Move_number > Lenmax:
                    Lenmax = Move_number
                if min(ACF_original) < ACFmin:
                    ACFmin = min(ACF_original)
                if max(ACF_original) > ACFmax:
                    ACFmax = max(ACF_original)
                    
                ACF_dict[replica[0]] = ACF_original
                Percentile_dict[replica[0]] = ci_values

                #? Select lag value to be within confidence interval
                LAG = 0
                confidence_values = 0
                for lag,corv_value in enumerate(ACF_original):
                    if ci_values[0][lag] <= corv_value <= ci_values[1][lag]:
                        LAG = lag
                        confidence_values += 1
                        if confidence_values == Confidence_points:
                            break
                if LAG == 0:
                    Treshold = 0.1                                          #? Arbitrarily selected limit
                    ACF_original = np.array(ACF_original)
                    manual_value = np.where(ACF_original <= Treshold)[0] 
                    LAG = manual_value[1]                                   #? Second element also chosen arbitrarily
                    # print(LAG)
                flog.write('  replica ' + str(replica[0])+ ' |  '+str(LAG) + '\n')
                flog.write('  --------- + ----\n')
                Lag_elements = replica[1][0::LAG]                           #? Select every n-paths
                if replica[0] == 0:
                    Uncorrelated_basis.append(np.vstack(Lag_elements))
                else:
                    Uncorrelated_paths.append(np.vstack(Lag_elements))
            else:
                acf_values = compute_ACF(Lengths_replica)
                flog.write('  replica ' + str(replica[0])+ ' |  NA\n')
                flog.write('  --------- + ----\n')
                ACF_dict[replica[0]] = np.zeros(20)
                Percentile_dict[replica[0]] = [np.zeros(20),np.zeros(20)]
                Uncorrelated_basis.append(np.zeros(5))
                Uncorrelated_paths.append(np.zeros(5))
        Uncorrelated_basis = np.vstack(Uncorrelated_basis)
        Uncorrelated_basis[:,4] /= sum(Uncorrelated_basis[:,4])
        Uncorrelated_basis = Uncorrelated_basis[:,[1,4]]
        Uncorrelated_paths = np.vstack(Uncorrelated_paths)
        New_path_selection = [Uncorrelated_basis,Uncorrelated_paths]
        #? Merged plot parameters --------------------------------------------------------------------------------- 
        plt.xlabel('lag', size=12)
        plt.ylabel('ACF(lag)', size=12)
        plt.legend(title='Replica',framealpha=0.9,edgecolor='grey',loc='center left', bbox_to_anchor=(1, 0.5))
        plt.xlim(0,Lenmax)
        plt.ylim(-1,1)
        plt.tight_layout()
        if Part == 0 or Part == False:
            name = str(Temperature) + 'K_ACF_Forward_A&B_process' if Direction == True else str(Temperature) + 'K_ACF_Backward_A&B_process'
        elif Part == 1 or Part == True:
            name = str(Temperature) + 'K_ACF_Forward_B&C_process' if Direction == True else str(Temperature) + 'K_BACF_ackward_B&C_process'
        name = name + '.pdf'
        plt.savefig(figures_path / 'ACF/' + name)
        plt.clf()
        plt.cla()
        plt.close()
        duration = timedelta(seconds=time.perf_counter()-starttime)
        flog.write('-- ACF calculated --\n')
        flog.write('   Time : ' + str(duration)+'\n')
        
        return ACF_dict, Percentile_dict, New_path_selection

    def ACF(Path:str,Temperature:int,Histograma:tuple,Natoms:int,State:list,Probabilities:ArrayLike,**kwargs)-> bool:
        '''
        Calculates the auto-correlation function

        Parameters
        ----------
        Path: str
                Path to energy files. 
        Temperature: int
                Temperature of the system.
        Histograma: tuple
                Contains the information of the energy basis histogram:
                Histograma[0] = E0_mean
                Histograma[1] = Energy values
                Histograma[2] = categories (or bins)
        Natoms: int 
                Number of atoms in the system.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)
        Probabilities: ArrayLike
                Array of dimension N x 2, with N the number of total accepted paths. First column is the order parameter of the
                path, second column is the reweighted probability.
        Confidence: int
                Optional. Confidence interval of the result, default value: 0.95
        ConfidencePts: int
                Optional. Number of points inside confidence interval for accepted LAG, default value: 2
        
        Returns
        -------
        ACF_dict: dictionary
            Dictionary with the ACF p/lag of every replica.
        Percentile_dict: dictionary
            Dictionary with the percentile calculations at given confidence interval. Each key contains two lists for lower and upper percentile. 
        New_path_selection: ArrayLike
            Array with paths selected every lag-value to reduce correlation.

        '''
        def compute_ACF(DataList):
            ACF         = []
            Move_number = len(DataList)
            lag_range   = range(1,Move_number)
            Nvar        = Move_number*np.var(DataList)
            mean_i      = np.mean(DataList)
            for step in lag_range:
                replica_i     = DataList[:-step] - mean_i
                replica_istep = DataList[step:] - mean_i
                acf           = np.dot(replica_i,replica_istep) / Nvar
                ACF.append(acf)
            
            return ACF

        # ############################################################################
        Confidence_interval = kwargs.get('Confidence',0.95)
        Confidence_points   = kwargs.get('ConfidencePts',2)
        Part                = State[0] 
        Direction           = State[1] 
        #? Read files
        Fnames              = [str(f) for f in os.listdir(Path) if f.startswith('energy_')]
        Fnames              = natsorted(Fnames)

        Fnames              = [Path+name for name in Fnames]
        Restart_times       = len([filename for filename in os.listdir(Path) if filename.startswith("order_0_")])
        temp                = Temperature
        
        hist_bins           = 100
        file_num            = int(len(Fnames)/Restart_times) if Restart_times != 0 else int(len(Fnames))
        # 
        key_list            = list(range(file_num)) 
        dict_lengths        = {k:[] for k in key_list}
        # mean_lengths        = []
        if Restart_times != 0: 
            starttime = time.perf_counter()
            for f_number in range(file_num):
                #? Group files by replica directory 
                replica_files = [file for file in Fnames if '_'+str(f_number)+ '_' in file] 
                EnergyFiles   = list(zip(replica_files,len(replica_files)*[Histograma],len(replica_files)*[hist_bins]))
                for i in range(len(replica_files)):
                    #? cycle, o_parameter, length, energy, initial_probability
                    test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Natoms=Natoms,Prints=False,)
                    #? Only lenghts are required for ACF
                    if len(test) != 0: 
                        dict_lengths[f_number].append(test) 
                if dict_lengths[f_number]:
                    dict_lengths[f_number] = np.concatenate(dict_lengths[f_number])
                    # mean_lengths.append(np.mean(dict_lengths[f_number]))
        elif Restart_times == 0:
            starttime   = time.perf_counter()
            EnergyFiles = list(zip(Fnames,len(Fnames)*[Histograma],len(Fnames)*[hist_bins]))
            for i in range(len(Fnames)):
                test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Prints=False,Natoms=Natoms)
                dict_lengths[i] = test

        Lenmax          = 0
        ACFmin          = 0
        ACFmax          = 0
        ACF_dict        = {}
        Percentile_dict = {}
        Uncorrelated_paths, Uncorrelated_basis = [], []
        flog.write('  - lag for ' + str(Confidence_points) + ' points inside confidence interval\n')
        flog.write('===\n')
        flog.write('              lag \n')
        flog.write('  --------- + ----\n')
        for replica in dict_lengths.items():
            if len(replica[1]) == 0:
                flog.write('  replica ' + str(replica[0])+ ' |  '+ 'No ACC paths\n')
                flog.write('  --------- + ----\n')
                pass
            else:
                Orders_replica  = replica[1][:,1]
                Lengths_replica = replica[1][:,2]
                #? The first 0-index gives thre rows where condition == True
                #? The second 0-index picks any of the found values of the np.where since all values have the same probability, 
                #? thus picking the first one is the same as picking the last or any other
                Probs = [Probabilities[np.where(Probabilities[:,0]==or_i)[0][0]][1] for or_i in Orders_replica]
                # Probs = np.array([np.nan_to_num(x) if np.isnan(x) else float(x) for x in Probs])
                if not all(val == 0 for val in Probs):
                    Probs         /= sum(Probs)
                    Original_pack  = [[i,j] for i,j in zip(Lengths_replica,Probs)]
                    #? Create bootstrap groups 
                    Lengths_groups = RETIS.BootstrapCollections(Original_pack)
                    acf_dictionary = {k[0]:compute_ACF(k[1][:,0]) for k in Lengths_groups.items()}
                    acf_array = np.array(list(acf_dictionary.values()))
                    ACF_original = acf_dictionary[0]
                else:
                    acf_array = np.array(compute_ACF(Lengths_replica))
                    ACF_original = acf_array
                    
                #? Calculate the confidence interval using percentiles of bootstrap values
                lower_percentile = (1.0 - Confidence_interval) / 2
                upper_percentile = 1 - lower_percentile
                ci_values = np.percentile(acf_array, [lower_percentile * 100, upper_percentile * 100], axis=0)

                #? Add replica ACF to plot
                Move_number = len(replica[1])
                lag_range = range(1,Move_number)
                plt.plot(lag_range,ACF_original,linestyle='dashed',marker='^',fillstyle='none',label=replica[0])
            
                if Move_number > Lenmax:
                    Lenmax = Move_number
                if min(ACF_original) < ACFmin:
                    ACFmin = min(ACF_original)
                if max(ACF_original) > ACFmax:
                    ACFmax = max(ACF_original)
                    
                ACF_dict[replica[0]]        = ACF_original
                Percentile_dict[replica[0]] = ci_values

                #? Select lag value to be within confidence interval
                LAG               = 0
                confidence_values = 0

                for lag,corv_value in enumerate(ACF_original):
                    if len(ci_values.shape) > 1:
                        low_limit = ci_values[0][lag]
                        up_limit  = ci_values[1][lag]
                    else:
                        low_limit = ci_values[0]
                        up_limit  = ci_values[1]
                    if low_limit <= corv_value <= up_limit:
                        LAG                = lag
                        confidence_values += 1
                        if confidence_values == Confidence_points:
                            break
                if LAG == 0:
                    Treshold     = 0.1                                          #? Arbitrarily selected limit
                    ACF_original = np.array(ACF_original)
                    if not np.isnan(ACF_original).all():
                        manual_value = np.where(ACF_original <= Treshold)[0] 
                        if len(manual_value) > 1:
                            LAG = manual_value[1]                           #? Second element also chosen arbitrarily
                        else:
                            LAG = 3
                    else: 
                        LAG = 3                                            #? Super arbitrarly selected limit
                    # print(LAG)
                flog.write('  replica ' + str(replica[0])+ ' |  '+str(LAG)+'\n')
                flog.write('  --------- + ----\n')
                Lag_elements = replica[1][0::LAG]                           #? Select every n-paths
                if replica[0] == 0:
                    Uncorrelated_basis.append(np.vstack(Lag_elements))
                else:
                    Uncorrelated_paths.append(np.vstack(Lag_elements))
        Uncorrelated_basis       = np.vstack(Uncorrelated_basis)
        Uncorrelated_basis[:,4] /= sum(Uncorrelated_basis[:,4])
        Uncorrelated_basis       = Uncorrelated_basis[:,[1,4]]
        Uncorrelated_paths       = np.vstack(Uncorrelated_paths)
        New_path_selection       = [Uncorrelated_basis,Uncorrelated_paths]
        #? Merged plot parameters --------------------------------------------------------------------------------- 
        plt.xlabel('lag', size=12)
        plt.ylabel('ACF(lag)', size=12)
        plt.legend(title='Replica',framealpha=0.9,edgecolor='grey',loc='center left', bbox_to_anchor=(1, 0.5))
        plt.xlim(0,Lenmax)
        plt.ylim(-1,1)
        plt.tight_layout()
        if Part == 0 or Part == False:
            name = str(Temperature) + 'K_ACF_Forward_A&B_process' if Direction == True else str(Temperature) + 'K_ACF_Backward_A&B_process'
        elif Part == 1 or Part == True:
            name = str(Temperature) + 'K_ACF_Forward_B&C_process' if Direction == True else str(Temperature) + 'K_BACF_ackward_B&C_process'
        name = 'ACF/' + name + '.pdf'
        plt.savefig(figures_path / name )
        plt.clf()
        plt.cla()
        plt.close()
        duration = timedelta(seconds=time.perf_counter()-starttime)
        flog.write('-- ACF calculated --\n')
        flog.write('   Time : ' + str(duration) + '\n')
        
        return ACF_dict, Percentile_dict, New_path_selection

    def Rcte_per_Path_2(Histogramdf:list|ArrayLike,Trajectories:ArrayLike,Interfaces:list,State:list,Temperature:int,Lavrg_neg:float,Probabilities:ArrayLike) -> list:
        '''
        Assings the initial probability to the paths (or trajectories) of the input argument.

        Parameters
        ----------
        Histogramdf: list or Array_like
                Contains the histogram information: average energy, all energy values, and categories (or bins). 
        Trajectories: ArrayLike
                Array with the information of all accepted paths.
        Interfaces: list
                Interfaces between stable states of the process.
        Temperature: int
                Temperature of the system.
        State: list
                Describes the part (state) of the system being processed. 
                    State[0] = Part (0/1).
                    State[1] = Direction (forward/backward)
        Lavrg_neg: float
                Average length of replica [0-]
        Probabilities: ArrayLike
                Array of dimension N x 2, with N the number of total accepted paths. First column is the order parameter of the
                path, second column is the reweighted probability.
                
        Returns
        -------
        dict_ensembles:   dict
        Ensemble_array:   dict
        Zs:               list
        ProbIDPlot_array: dict
        All dict objects contain the following information: ['Cycle', 'L_max','Length','Energy','Probability']
        '''
        
        def EnsemblesZvalues(Interfaces,Paths,HistogramFrequencies):
            Hdf = HistogramFrequencies
            Merged_dictionary = defaultdict(list)
            for i,j in enumerate(Interfaces):
                valid_paths = Paths[Paths[:,1]>j]
                if valid_paths.size != 0:
                    Merged_dictionary[i].append(valid_paths)

            #* Merge the arrays of an ensemble
            Zs = [] #? To store the normalization constant(s)
            Zs.append(Hdf['Freq'].sum())  
            Ensemble_array   = {}
            for i in Merged_dictionary:
                Complete_ensemble_i = np.vstack(Merged_dictionary[i])
                cnorm               = sum(Complete_ensemble_i[:,4])
                Zs.append(cnorm)
                Complete_ensemble_i[:,4] = Complete_ensemble_i[:,4]/cnorm
                Complete_ensemble_i =  Complete_ensemble_i[Complete_ensemble_i[:,1].argsort()]
                # ensemble_df = pd.DataFrame(Complete_ensemble_i, columns=['Cycle', 'L_max','Length','Energy','Probability'])
                Ensemble_array[i] = Complete_ensemble_i
            
            lavrg_plus = np.average(Ensemble_array[0][:,2]) 

            return Ensemble_array, Zs, lavrg_plus
        

        Part = State[0] 
        Direction = State[1] 
        # --------------------
        Pathgroups = {}
        Totalpaths = len(Trajectories)
        #? To get trajectories sorted by increasing order parameter uncomment next line
        for i in range(1,Totalpaths+1):
            Pathgroups[i] = Trajectories[:i]

        # ! Parallel function in here using DoEnsembles and weights (maybe also crossing probability)?
        All_RateConstants, fluxes = [], []
        for i,group in enumerate(Pathgroups.values()):
            Ensemble_i = EnsemblesZvalues(Interfaces=Interfaces,Paths=group,HistogramFrequencies=Histogramdf)
            #! Bootstrap on ensembles to get error of rate constant 
            Ws_i = RETIS.Weights(Z_values=Ensemble_i[1],Prints=False)
            CrossProb_i, *_ = RETIS.CrossingProbability(Ensembles=Ensemble_i[0],Interfaces=Interfaces,Weights=Ws_i,Embedded=True)
            flux_i = 1 /(Lavrg_neg + Ensemble_i[2])
            RateCte_i = flux_i*CrossProb_i
            All_RateConstants.append(RateCte_i)
        #!
        MEAN_all = np.mean(All_RateConstants)
        sem_all = np.std(All_RateConstants)/math.sqrt(len(All_RateConstants))
        #!

        #!  Crossing probability and uncertainty
        Probs = [Probabilities[np.where(Probabilities[:,0]==or_i)[0][0]][1] for or_i in Trajectories[:,1]]

        # Probs = np.array([np.nan_to_num(x) if np.isnan(x) else float(x) for x in Probs])
        if not all(v == 0 for v in Probs):
            Probs /= sum(Probs)
            Complete_init_trajectories = [[i,j] for i,j in zip(Trajectories,Probs)]
            Ensemble_groups = RETIS.BootstrapCollections(Complete_init_trajectories)
            Cross_probabilities, Fluxes = [], []
            for i,group_i in enumerate(Ensemble_groups.values()):
                group = np.array([np.array(vals) for vals in group_i[:,0]])
                Ensemble_i = EnsemblesZvalues(Interfaces=Interfaces,Paths=group,HistogramFrequencies=Histogramdf)
                Ws_i = RETIS.Weights(Z_values=Ensemble_i[1],Prints=False)
                # #######################################################
                CrossProb_i, *_ = RETIS.CrossingProbability(Ensembles=Ensemble_i[0],Interfaces=Interfaces,Weights=Ws_i,Embedded=True)
                Cross_probabilities.append(CrossProb_i)
                # #######################################################
                flux_i = 1/(Lavrg_neg + Ensemble_i[2])
                # flux_i = 1/(flux_i + Ensemble_i[2])
                Fluxes.append(flux_i)
                
            Cross_probability_mean = np.mean(Cross_probabilities)
            Cross_probability_error = np.std(Cross_probabilities)/math.sqrt(len(Cross_probabilities))
            Flux_mean  = np.mean(Fluxes)
            Flux_error = np.std(Fluxes)/math.sqrt(len(Fluxes)) 
            Rconstant_final = Cross_probability_mean*Flux_mean
            Rconstant_error = math.sqrt((Cross_probability_mean*Flux_error)**2 + (Flux_mean*Cross_probability_error)**2)
            #!
        else:
            flog.write('-~- WARNING -~-\n')
            flog.write('    All matching reweighted probabilities are zero\n')
            Rconstant_final = 0
            Rconstant_error = 0

        # !!!!!! Errors updated to sem not just std
        MEAN_all_file = "%0.02e" % MEAN_all if RETIS.is_scientific_notation(MEAN_all) else "%0.04f" % MEAN_all
        sem_all_file = "%0.02e" % sem_all if RETIS.is_scientific_notation(sem_all) else "%0.04f" % sem_all
        Rconstant_final_file = "%0.02e" % Rconstant_final if RETIS.is_scientific_notation(Rconstant_final) else "%0.04f" % Rconstant_final
        Rconstant_error_file = "%0.02e" % Rconstant_error if RETIS.is_scientific_notation(Rconstant_error) else "%0.04f" % Rconstant_error
        # print('Rate constant')
        # print('First calculation ',MEAN_all_file,'+/-',sem_all_file)
        # print('Second calculation',Rconstant_final_file,'+/-',Rconstant_error_file)
        # print('-------------------------------')
        #? Plot parameters --------------------------------------------------------------------------------- 
        paths = range(1,len(All_RateConstants)+1)
        plt.plot(paths,All_RateConstants)#,marker='^',linestyle='dashed',fillstyle='none')  
        plt.xlabel('Number of paths', size=12)
        plt.ylabel('Rate constant', size=12)
        # plt.tick_params(axis='both',direction='inout',length=6,width=0.5,labelsize=11,which='major', top=True, right=True)
        plt.xlim(0,max(paths))
        er_minus = All_RateConstants[-1] - Rconstant_error
        er_plus  = All_RateConstants[-1] + Rconstant_error
        plt.fill_between(np.linspace(0,max(paths),100), er_minus, er_plus, alpha=0.8,hatch="//",facecolor="none",edgecolor="g",linewidth=0)
        max_ylim = max([er_plus,max(All_RateConstants)])
        plt.ylim(min(All_RateConstants),max_ylim*1.1)
        plt.tight_layout()
        if Part == 0 or Part == False:
            name = str(Temperature) + 'K_RateConstant_Forward_A&B_process' if Direction == True else str(Temperature) + 'K_RateConstant_Backward_A&B_process'
        elif Part == 1 or Part == True:
            name = str(Temperature) + 'K_RateConstant_Forward_B&C_process' if Direction == True else str(Temperature) + 'K_RateConstant_Backward_B&C_process'
        name = name + '.pdf'
        plt.savefig(figures_path / name)
        plt.clf()
        plt.cla()
        plt.close()

        return All_RateConstants

    def Rcte_per_Path(Histogramdf:list|ArrayLike,Trajectories:ArrayLike,Interfaces:list,State:list,Temperature:int,Lavrg_neg:float,Probabilities:ArrayLike,**kwargs) -> list:
        '''
        Assings the initial probability to the paths (or trajectories) of the input argument.

        Parameters
        ----------
        Histogramdf: list or Array_like
                Contains the histogram information: average energy, all energy values, and categories (or bins). 
        Trajectories: ArrayLike
                Array with the information of all accepted paths.
        Interfaces: list
                Interfaces between stable states of the process.
        Temperature: int
                Temperature of the system.
        State: list
                Describes the part (state) of the system being processed. 
                    State[0] = Part (0/1).
                    State[1] = Direction (forward/backward)
        Lavrg_neg: float
                Average length of replica [0-]
        Probabilities: ArrayLike
                Array of dimension N x 2, with N the number of total accepted paths. First column is the order parameter of the
                path, second column is the reweighted probability.
                
        Returns
        -------
        dict_ensembles:   dict
        Ensemble_array:   dict
        Zs:               list
        ProbIDPlot_array: dict
        All dict objects contain the following information: ['Cycle', 'L_max','Length','Energy','Probability']
        '''
        
        def EnsemblesZvalues(Interfaces,Paths,HistogramFrequencies):
            Hdf = HistogramFrequencies
            Merged_dictionary = defaultdict(list)
            for i,j in enumerate(Interfaces):
                valid_paths = Paths[Paths[:,1]>j]
                if valid_paths.size != 0:
                    Merged_dictionary[i].append(valid_paths)

            #* Merge the arrays of an ensemble
            Zs = [] #? To store the normalization constant(s)
            Zs.append(Hdf['Freq'].sum())  
            Ensemble_array   = {}
            for i in Merged_dictionary:
                #? columns=['Cycle', 'L_max','Length','Energy','Probability']
                Complete_ensemble_i = np.vstack(Merged_dictionary[i])
                cnorm               = sum(Complete_ensemble_i[:,4])
                Zs.append(cnorm)
                Complete_ensemble_i[:,4] = Complete_ensemble_i[:,4]/cnorm
                Complete_ensemble_i =  Complete_ensemble_i[Complete_ensemble_i[:,1].argsort()]
                Ensemble_array[i] = Complete_ensemble_i
            
            lavrg_plus = np.mean(Ensemble_array[0][:,2]) 

            return Ensemble_array, Zs, lavrg_plus
        

        Part          = State[0] 
        Direction     = State[1] 
        plot_desition = kwargs.get('Plot',False)
        # --------------------
        Pathgroups = {}
        Totalpaths = len(Trajectories)
        #? To get trajectories sorted by increasing order parameter uncomment next line
        for i in range(1,Totalpaths+1):
            Pathgroups[i] = Trajectories[:i]

        #!  Crossing probability and uncertainty
        Probs = [Probabilities[np.where(Probabilities[:,0]==or_i)[0][0]][1] for or_i in Trajectories[:,1]]

        if not all(v == 0 for v in Probs):
            Probs /= sum(Probs)
            Complete_init_trajectories = [[i,j] for i,j in zip(Trajectories,Probs)]
            # ! change to 300 cycles
            Ensemble_groups = RETIS.BootstrapCollections(Complete_init_trajectories,Cycles=10)
            Bootstrap_constants_dict     = {}
            Bootstrap_probabilities_dict = {}
            for i,group_i in enumerate(Ensemble_groups.values()):
                Pathgroups = {}
                All_RateConstants, All_CrossingProbabilities = [], []
                group = np.array([np.array(vals) for vals in group_i[:,0]])
                # .Create dictionary to store paths in one-by-one increments .................................
                for r in range(1,group.shape[0]+1):
                    Pathgroups[r] = group[:r]
                # .Rate constant for each group of paths .....................................................
                for group in Pathgroups.values():
                    Ensemble_array_i, Zs_i, lavrg_plus_i = EnsemblesZvalues(Interfaces=Interfaces,Paths=group,HistogramFrequencies=Histogramdf)
                    Ws_i = RETIS.Weights(Z_values=Zs_i,Prints=False)
                    CrossProb_i, *_ = RETIS.CrossingProbability(Ensembles=Ensemble_array_i,Interfaces=Interfaces,Weights=Ws_i,Embedded=True)
                    flux_i = 1/(Input_data['Retis_Cycle']*Input_data['Timestep']*(Lavrg_neg + lavrg_plus_i))
        
                    RateCte_i = flux_i*CrossProb_i
                    All_CrossingProbabilities.append(CrossProb_i)
                    All_RateConstants.append(RateCte_i)
                Bootstrap_constants_dict[i] = All_RateConstants
                Bootstrap_probabilities_dict[i] = All_CrossingProbabilities[-1]
                #!
                mean_i = np.mean(All_RateConstants)
                sem_i  = np.std(All_RateConstants)/math.sqrt(len(All_RateConstants))
                '''
                Rconstant_error = np.sqrt((Cross_probability_mean*Flux_error)**2 + (Flux_mean*Cross_probability_error)**2)
                '''
                # ! ............................
            Bootstrap_constants_array = np.array([Bootstrap_constants_dict[i] for i in range(len(Bootstrap_constants_dict.keys()))])
            Final_rate_constants = np.mean(Bootstrap_constants_array,axis=0)
            Final_sem = np.std(Bootstrap_constants_array,axis=0)/math.sqrt(len(Bootstrap_constants_array))
            #!
        else:
            flog.write('-~- WARNING -~-\n')
            flog.write('    All matching reweighted probabilities are zero\n')
            Rconstant_final = 0
            Rconstant_error = 0

        # title = 'Vacancy-cluster AB' if Part == 0 and Direction == True else 'Vacancy-cluster BA' if Part == 0 and Direction == False else 'Vacancy-cluster AB' if Part == 1 and Direction == True else 'Vacancy-cluster BA'
        # print(title)
        # print('(+) length:          ',lavrg_plus_i)
        # print('(-) length:          ',Lavrg_neg)
        # print('Rate constant:       ',Final_rate_constants[-1]*1000,'+/-',Final_sem[-1]*1000)
        # # print('Flux:                ',flux_i,'ps^-1')
        # print('Flux:                ',flux_i*1000,'ns^-1')
        # print('Crossing probability:',CrossProb_i)
        # print('-------------------------------')
        
        if plot_desition == True:
            #? Plot parameters --------------------------------------------------------------------------------- 
            paths = range(1,len(Final_rate_constants)+1)
            plt.plot(paths,Final_rate_constants,)#marker='^',linestyle='dashed',fillstyle='none')
            plt.xlabel('Number of paths')
            plt.ylabel('Rate constant')
            plt.xlim(0,max(paths))
            er_minus = Final_rate_constants[-1] - Final_sem[-1]
            er_plus  = Final_rate_constants[-1] + Final_sem[-1]
            plt.fill_between(np.linspace(0,max(paths),100), er_minus, er_plus, alpha=0.8,hatch="//",facecolor="none",edgecolor="g",linewidth=0)
            max_ylim = max([er_plus,max(Final_rate_constants)])
            plt.ylim(min(Final_rate_constants),max_ylim*1.1)
            plt.tight_layout()
            if Part == 0 or Part == False:
                name = str(Temperature) + 'K_RateConstant_Forward_A&B_process' if Direction == True else str(Temperature) + 'K_RateConstant_Backward_A&B_process'
            elif Part == 1 or Part == True:
                name = str(Temperature) + 'K_RateConstant_Forward_B&C_process' if Direction == True else str(Temperature) + 'K_RateConstant_Backward_B&C_process'
            name = name + '.pdf'
            plt.savefig(figures_path / name)
            plt.clf()
            plt.cla()
            plt.close()
        
        return Bootstrap_probabilities_dict

    def TrajectoryInformation(Data:list,Temperature:int,Natoms:int,**kwargs) -> ArrayLike:
        '''
        Calculates the energies and initial probabilities of accepted paths on passed file.

        Parameters
        ----------
        Data: list
                In this order: file name, histogram information, number of bins.
                The histogram information is composed by (in this order): average energy, 
                basis energy dataframe, histogram categories (or bins).
        Temperature: int or float
                Temperature of the system.
        Prints: bool
                Disiplay (or not) status messages.
        Natoms: int
                Number of atoms in the system.
        
        Returns
        -------
        data_array: ArrayLike
                Array with all information of selected paths.
                On each row: cycle, o_parameter, length, energy, initial_probability
        
        See Also
        --------
        PathEnsembles function
        '''

        Prints = kwargs.get('Prints', False)
        fname     = Data[0]
        Histdata  = Data[1]
        hist_bins = Data[2]

        E0_mean = Histdata[0]
        df      = Histdata[1]
        cats    = Histdata[2]  #? Histogram bins (categories)
        
        temp = Temperature
        k    = 8.617333262e-5
        beta = 1/(k*temp)

        # ++++++++++++++++++++++++++ L_max, Cycle, L_max, Length, Energy +++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # ++++++++++++++++++++++++++ Energy file +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        dict_files = {}
        Cycle, EV, Lambdas, Lengths, Probability = [], [], [], [], []
        name = fname.split(os.path.sep)[-1]
        lines_efiles = open(fname,'r').readlines()
        Name = os.path.split(fname)[1]
        if Prints==True: print('File:',Name)
        shootings, Allaccepteds = [], []
        for i in range(len(lines_efiles)):
            if 'sh' in lines_efiles[i] and 'ACC' not in lines_efiles[i]:
                shootings.append([i,lines_efiles[i]])
            if 'ACC, move: (\'sh' in lines_efiles[i] and i < len(lines_efiles) -1:
                Allaccepteds.append([i,lines_efiles[i]])

        #! Replace rejected paths with previous accepted. Modification added on 9-Oct-2023
        if len(Allaccepteds) > 0:
            Allacceptedsrows = [int(i) for i in np.array(Allaccepteds)[:,0].tolist()]
            accepteds = np.array(Allaccepteds)
            for i,j in enumerate(shootings):
                if int(j[0]) > int(accepteds[0,0]):
                    ac_r = np.array([int(i) for i in accepteds[:,0]])
                    path_accepted = ac_r[ac_r < int(j[0])]                                  #? previous accepted paths
                    if len(path_accepted) == 0: pass
                    else: path_where = np.where(accepteds[:,0] == str(path_accepted[-1]))   #? select previous valid path
                    row = accepteds[path_where].flatten()                                   #? reduce to 1-D array
                    Allacceptedsrows.append(int(row[0]))
                else:
                    pass
        
            for path in Allacceptedsrows:
                vals = lines_efiles[path].split()
                cycleNum = int(vals[2].replace(',', ''))
                Cycle.append(cycleNum)
                if lines_efiles[path+2].lstrip().startswith('0') and len(lines_efiles[path+2].split()) == 3:
                    vals_d = lines_efiles[path+2].split()
                    Kinetic = float(vals_d[1])
                    Potential = float(vals_d[2])
                    Energy =  Potential + Kinetic #- E0_mean
                    EV.append(Energy)
                elif lines_efiles[path+2].lstrip().startswith('0') and len(lines_efiles[path+2].split()) > 3:
                    vals_d = lines_efiles[path+2].split()
                    Enthalpy = float(vals_d[3])
                    Volume = float(vals_d[4])
                    if Enthalpy == 'nan': print('Careful here!') 
                    Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) - E0_mean
                    EV.append(Energy)  #np.abs(Energy))
        #! End of modification

        if Prints==True:
            flog.write('-~- WARNING: No ACC paths in this file! -~-\n') if len(Cycle) == 0 else print('--- Accepted paths: ' + str(len(Cycle))+'\n')
            flog.write('-> Energies done\n')

        # ++++++++++++++++++++++++++ PathEnsemble file ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        fnamep = fname.replace('energy_','pathensemble_')
        lines_pfiles = open(fnamep,'r').readlines()
        missing_sh, accepteds_sh = [], []
        for j in range(len(lines_pfiles)):
            line_number = j
            if 'sh' in lines_pfiles[j] and j > 0:
                paths = lines_pfiles[line_number].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                missing_sh.append([line_number,l_max,lent,lines_pfiles[line_number]])
            if 'ACC sh' in lines_pfiles[j]:
                paths = lines_pfiles[line_number].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                Lambdas.append(l_max) 
                Lengths.append(lent)
                accepteds_sh.append([line_number,l_max,lent,lines_pfiles[line_number]])
        #! Replace rejected paths with previous accepted. Modification added on 9-Oct-2023
        if len(accepteds_sh) > 0:
            missing_sh = np.array(missing_sh)
            accepteds_sh = np.array(accepteds_sh)
            ac_r = np.array([int(i) for i in accepteds_sh[:,0]])
            for i,j in enumerate(missing_sh):
                if 'ACC' not in j[3] and int(j[0]) > int(accepteds_sh[0,0]):
                    path_accepted = ac_r[ac_r < int(j[0])]                                  #? previous accepted paths
                    if len(path_accepted) == 0: 
                        pass
                    else: 
                        path_where = np.where(accepteds_sh[:,0] == str(path_accepted[-1]))  #? select previous valid path
                        row = accepteds_sh[path_where].flatten()                            #? reduce to 1-D array
                        Lambdas.append(float(row[1]))
                        Lengths.append(float(row[2]))
                else:
                    pass
        #! End of modification

        if Prints==True: flog.write('-> Lengths done\n')
        # ++++++++++++++++++++++++++ Initial probability +++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        for i in EV:
            ce = cats.contains(i)  
            if not any(ce) == True:
                if    i < cats[0].left: location = np.array(hist_bins*[False]); location[0] = True 
                elif  i > cats[-1].right:location = np.array(hist_bins*[False]); location[-1] = True
                prob = df['Freq'][location]*cats.length[location]
            else: 
                prob = df['Freq'][ce]*cats.length[ce]
            Probability.append(prob.values[0])
        if Prints==True: flog.write('-> Probabilities done\n')

        #* Create array of the selected data 
        #? cycle, o_parameter, length, energy, initial_probability
        data = list(zip(Cycle,Lambdas,Lengths,EV,Probability))
        data_array = np.array(data)
        key = str(name.strip('energy_.txt'))
        dict_files[key] = data_array
        
        return data_array

    def EnergyBasisHistogram(path:str,Natoms:int,Temperature:int|float,n_bins:int,FigurePath:str,State:list) -> tuple:
        '''
        Reads all energy.txt files on path and calculates the energies to create a histogram.

        Parameters
        ----------
        path: str
                Path to energy files. 
        Natoms: int 
                Number of atoms in the system.
        Temperature: int
                Temperature of the system.
        n_bins: int
                Number of bins to create the normalized energy histogram.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)

        Returns
        -------
        Histograma_data: Tuple
                Array of shpae (1,3). Elements of the array:
                    Histograma_data[0,1] = float
                    Histograma_data[0,1] = pd.DataFrame
                    Histograma_data[0,1] = pd.IntervalIndex
        
        See Also
        --------
        HistogramData function in RETIS class
        '''
        
        k = 8.617333262e-5
        beta = 1/(k*Temperature)
        Energies=[]

        Restart_times = len([filename for filename in os.listdir(path) if filename.startswith("order_0_")])
        if Restart_times == 0:
            cycles = []
            with open(path + 'energy_000.txt') as file:
                    lines = file.readlines()
            #! Include rejected paths with previous accepted. Modification added on 9-Oct-2023.
            shootings = []
            for line_number, line in enumerate(lines):
                if 'sh' in line:
                    shootings.append([line_number,line])
            shootings = np.array(shootings)
            accepteds = shootings[['ACC' in shootings[i,1] for i in range(len(shootings))]]
            if len(accepteds) > 0:
                for i,j in enumerate(shootings):
                    if 'ACC' not in j[1] and int(j[0]) > int(accepteds[0,0]):
                        ac_r = np.array([int(i) for i in accepteds[:,0]])
                        path_accepted = ac_r[ac_r < int(j[0])]                                  #? previous accepted paths
                        if len(path_accepted) == 0: pass
                        else: path_where = np.where(accepteds[:,0] == str(path_accepted[-1]))   #? select previous valid path
                        row = accepteds[path_where].flatten()                                   #? reduce to 1-D array
                        cycles.append(int(row[0]) + 2)
                    else:
                        pass
            #! End of moddification

            for line_number, line in enumerate(lines):
                if 'ACC, move: (\'sh' in line:
                    cycles.append(line_number+2)
                    
            for cycle in cycles:
                if cycle < len(lines):
                    i = 0
                    while '# Cycle:' not in lines[cycle+i]:
                        if 'nan' not in lines[cycle+i]:
                            if len(lines[cycle+i].split()) < 4:
                                Potential = float(lines[cycle+i].split()[1])
                                Kinetic = float(lines[cycle+i].split()[2])
                                Energy = Potential + Kinetic
                            else:
                                Enthalpy = float(lines[cycle+i].split()[3])
                                Volume = float(lines[cycle+i].split()[4])
                                Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume)  
                            Energies.append(Energy)
                        i += 1
                        if cycle+i >= len(lines):                                                #? break loop when you reach the last line
                            break
        else:
            for restart in range(Restart_times):
                f_num = '00' + str(restart) if restart < 10 else '0' + str(restart)
                cycles = []
                with open(path + 'energy_0_' + f_num + '.txt') as file:
                        lines = file.readlines()

                #! Replace rejected paths rwith previous accepted. Modification added on 9-Oct-2023.
                shootings = []
                for line_number, line in enumerate(lines):
                    if 'sh' in line:
                        shootings.append([line_number,line])
                shootings = np.array(shootings)
                accepteds = shootings[['ACC' in shootings[i,1] for i in range(len(shootings))]] #? array of accepted paths
                if len(accepteds) > 0:
                    for i,j in enumerate(shootings):
                        if 'ACC' not in j[1] and int(j[0]) > int(accepteds[0,0]):
                            ac_r = np.array([int(i) for i in accepteds[:,0]])
                            path_accepted = ac_r[ac_r < int(j[0])]                              #? previous accepted paths
                            if len(path_accepted) == 0: pass
                            else: 
                                path_where = np.where(accepteds[:,0] == str(path_accepted[-1])) #? select previous valid path
                                row = accepteds[path_where].flatten()                           #? reduce to 1-D array
                                cycles.append(int(row[0]) + 2)
                        else:
                            pass
                #! End of modification
                for line_number, line in enumerate(lines):
                    if 'ACC, move: (\'sh' in line:
                        cycles.append(line_number+2)
                for step, cycle in enumerate(cycles):
                    if cycle < len(lines):
                        i = 0
                        while '# Cycle:' not in lines[cycle+i]:
                            if 'nan' not in lines[cycle+i]:
                                Enthalpy = float(lines[cycle+i].split()[3])
                                Volume = float(lines[cycle+i].split()[4])
                                Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) 
                                Energies.append(Energy)
                            i += 1
                            if cycle+i == len(lines):                                          #? break loop when you reach the last line
                                break
        
        Part = State[0]
        Direction = State[1]
        Histograma_data = RETIS.HistogramData(Energies=Energies,n_bins=n_bins,Temp=Temperature,FigurePath=FigurePath,Part=Part,Direction=Direction)

        return Histograma_data

    def TrajectoryInformationBasis(Data:list,Temperature:int,Natoms:int) -> ArrayLike:
        '''
        Calculates the energies and initial probabilities of accepted paths on passed file.

        Parameters
        ----------
        Data: list
                In this order: file name, average energy, basis energy dataframe, histogram categories (or bins).
        Temperature: int or float
                Temperature of the system.
        Natoms: int
                Number of atoms in the system.
        
        Returns
        -------
        data_array: ArrayLike
                Array with all information of selected paths.
                On each row: cycle, o_parameter, length, energy, initial_probability
        
        See Also
        --------
        DirecotryZeroPaths function
        '''
        
        fname = Data[0]
        Histdata = Data[1]
        hist_bins = Data[2]
        
        temp= Temperature
        k = 8.617333262e-5
        beta = 1/(k*temp)

        E0_mean = Histdata[0]
        df      = Histdata[1]
        cats    = Histdata[2] #? categories
        # #############
        # ++++++++++++++++++++++++++ L_max, Cycle, L_max, Length, Energy +++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # ++++++++++++++++++++++++++ Energy file +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        Cycle, EV, Lambdas, Lengths, Probability = [], [], [], [], []
        name = fname.split(os.path.sep)[-1]
        lines_efiles = open(fname,'r').readlines()
        Name = os.path.split(fname)[1]
        shootings, Allaccepteds = [], []
        for i in range(len(lines_efiles)):
            if 'sh' in lines_efiles[i] and 'ACC' not in lines_efiles[i]:
                shootings.append([i,lines_efiles[i]])
            if 'ACC, move: (\'sh' in lines_efiles[i] and i < len(lines_efiles) -1:
                Allaccepteds.append([i,lines_efiles[i]])

        #! Modification to add rejected paths. 9-Oct-2023
        if len(Allaccepteds) > 0:
            Allacceptedsrows = [int(i) for i in np.array(Allaccepteds)[:,0].tolist()]
            accepteds = np.array(Allaccepteds)
            for i,j in enumerate(shootings):
                if int(j[0]) > int(accepteds[0,0]):
                    ac_r = np.array([int(i) for i in accepteds[:,0]])
                    path_accepted = ac_r[ac_r < int(j[0])]                                  #? previous accepted paths
                    if len(path_accepted) == 0: pass
                    else: path_where = np.where(accepteds[:,0] == str(path_accepted[-1]))   #? select previous valid path
                    row = accepteds[path_where].flatten()                                   #? reduce to 1-D array
                    Allacceptedsrows.append(int(row[0]))
                else:
                    pass
        
            for path in Allacceptedsrows:
                vals = lines_efiles[path].split()
                cycleNum = int(vals[2].replace(',', ''))
                Cycle.append(cycleNum)
                if lines_efiles[path+2].lstrip().startswith('0') and len(lines_efiles[path+2].split()) == 3:
                    vals_d = lines_efiles[path+2].split()
                    Kinetic = float(vals_d[1])
                    Potential = float(vals_d[2])
                    Energy =  Potential + Kinetic #- E0_mean
                    EV.append(Energy)
                elif lines_efiles[path+2].lstrip().startswith('0') and len(lines_efiles[path+2].split()) > 3:
                    vals_d = lines_efiles[path+2].split()
                    Enthalpy = float(vals_d[3])
                    Volume = float(vals_d[4])
                    if Enthalpy == 'nan': flog.write('Warning: NaN value found.\n') 
                    Energy = Enthalpy - Natoms*(1/beta)*np.log(Volume) - E0_mean
                    EV.append(Energy)  #np.abs(Energy))
        #! End of modification

        # ++++++++++++++++++++++++++ PathEnsemble file ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        fnamep = fname.replace('energy_','pathensemble_')
        lines_pfiles = open(fnamep,'r').readlines()
        missing_sh, accepteds_sh = [], []
        for j in range(len(lines_pfiles)):
            line_number = j
            if 'sh' in lines_pfiles[j] and j > 0:
                paths = lines_pfiles[line_number].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                missing_sh.append([line_number,l_max,lent,lines_pfiles[line_number]])
            if 'ACC sh' in lines_pfiles[j]:
                paths = lines_pfiles[line_number].split()
                l_max = float(paths[10])
                lent = int(paths[6])
                Lambdas.append(l_max) 
                Lengths.append(lent)
                accepteds_sh.append([line_number,l_max,lent,lines_pfiles[line_number]])
        # ! Modification to add rejected paths. 9-Oct-2023
        if len(accepteds_sh) > 0:
            missing_sh = np.array(missing_sh)
            accepteds_sh = np.array(accepteds_sh)
            ac_r = np.array([int(i) for i in accepteds_sh[:,0]])
            for i,j in enumerate(missing_sh):
                if 'ACC' not in j[3] and int(j[0]) > int(accepteds_sh[0,0]):
                    path_accepted = ac_r[ac_r < int(j[0])]                                  #? previous accepted paths
                    if len(path_accepted) == 0: 
                        pass
                    else: 
                        path_where = np.where(accepteds_sh[:,0] == str(path_accepted[-1]))  #? select previous valid path
                        row = accepteds_sh[path_where].flatten()                            #? reduce to 1-D array
                        Lambdas.append(float(row[1]))
                        Lengths.append(float(row[2]))
                else:
                    pass
        # ! End of modification

        for i in EV:
            ce = cats.contains(i)  
            if not any(ce) == True:
                if    i < cats[0].left: location = np.array(hist_bins*[False]); location[0] = True 
                elif  i > cats[-1].right:location = np.array(hist_bins*[False]); location[-1] = True
                prob = df['Freq'][location]*cats.length[location]
            else: 
                prob = df['Freq'][ce]*cats.length[ce]
            Probability.append(prob.values[0])
            
        #* Create array of the selected data 
        #? cycle, o_parameter, length, energy, initial_probability
        data = list(zip(Cycle,Lambdas,Lengths,EV,Probability))
        data_array = np.array(data)
        key = str(name.strip('energy_.txt'))
        # dict_files[key] = data_array
        
        return data_array

    def ACF_updated(Path:str,Temperature:int,Histograma:tuple,Natoms:int,State:list,Probabilities:ArrayLike,**kwargs)-> bool:
        '''
        Calculates the auto-correlation function

        Parameters
        ----------
        Path: str
                Path to energy files. 
        Temperature: int
                Temperature of the system.
        Histograma: tuple
                Contains the information of the energy basis histogram:
                Histograma[0] = E0_mean
                Histograma[1] = Energy values
                Histograma[2] = categories (or bins)
        Natoms: int 
                Number of atoms in the system.
        State: list
                Describes the part (state) of the system being processed. 
                State[0] = Part (0/1)
                State[1] = Direction (forward/backward)
        Probabilities: ArrayLike
                Array of dimension N x 2, with N the number of total accepted paths. First column is the order parameter of the
                path, second column is the reweighted probability.
        Confidence: int
                Optional. Confidence interval of the result, default value: 0.95
        ConfidencePts: int
                Optional. Number of points inside confidence interval for accepted LAG, default value: 2
        
        Returns
        -------
        ACF_dict: dictionary
            Dictionary with the ACF p/lag of every replica.
        Percentile_dict: dictionary
            Dictionary with the percentile calculations at given confidence interval. Each key contains two lists for lower and upper percentile. 
        New_path_selection: ArrayLike
            Array with paths selected every lag-value to reduce correlation.

        '''
        def compute_ACF(DataList):
            ACF         = []
            Move_number = len(DataList)
            lag_range   = range(1,Move_number)
            Nvar        = Move_number*np.var(DataList)
            mean_i      = np.mean(DataList)
            for step in lag_range:
                replica_i     = DataList[:-step] - mean_i
                replica_istep = DataList[step:] - mean_i
                acf           = np.dot(replica_i,replica_istep) / Nvar
                ACF.append(acf)
            
            return ACF

        # ############################################################################
        Confidence_interval = kwargs.get('Confidence',0.95)
        Confidence_points   = kwargs.get('ConfidencePts',2)
        hist_bins           = kwargs.get('hist_bins',100)
        Part                = State[0] 
        Direction           = State[1] 
        #? Read files
        Fnames              = [str(f) for f in os.listdir(Path) if f.startswith('energy_')]
        Fnames              = natsorted(Fnames)

        Fnames              = [Path+name for name in Fnames]
        Restart_times       = len([filename for filename in os.listdir(Path) if filename.startswith("order_0_")])
        file_num            = int(len(Fnames)/Restart_times) if Restart_times != 0 else int(len(Fnames))
        temp                = Temperature
        
        # 
        key_list            = list(range(file_num)) 
        dict_lengths        = {k:[] for k in key_list}
        if Restart_times != 0: 
            starttime = time.perf_counter()
            for f_number in range(file_num):
                #? Group files by replica directory 
                replica_files = [file for file in Fnames if '_'+str(f_number)+ '_' in file] 
                EnergyFiles   = list(zip(replica_files,len(replica_files)*[Histograma],len(replica_files)*[hist_bins]))
                for i in range(len(replica_files)):
                    #? cycle, o_parameter, length, energy, initial_probability
                    test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Natoms=Natoms,Prints=False,)
                    #? Only lenghts are required for ACF
                    if len(test) != 0: 
                        dict_lengths[f_number].append(test) 
                if dict_lengths[f_number]:
                    dict_lengths[f_number] = np.concatenate(dict_lengths[f_number])
        elif Restart_times == 0:
            starttime   = time.perf_counter()
            EnergyFiles = list(zip(Fnames,len(Fnames)*[Histograma],len(Fnames)*[hist_bins]))
            for i in range(len(Fnames)):
                test = RETIS.TrajectoryInformation(Data=EnergyFiles[i],Temperature=temp,Prints=False,Natoms=Natoms)
                dict_lengths[i] = test

        Lenmax          = 0
        ACFmin          = 0
        ACFmax          = 0
        ACF_dict        = {}
        Percentile_dict = {}
        Uncorrelated_paths, Uncorrelated_basis = [], []
        flog.write('  - lag for ' + str(Confidence_points) + ' points inside confidence interval\n')
        flog.write('===\n')
        flog.write('              lag \n')
        flog.write('  --------- + ----\n')
        for key, values in dict_lengths.items():
            if len(values) == 0:
                flog.write('  replica ' + str(key)+ ' |  '+ 'No ACC paths\n')
                flog.write('  --------- + ----\n')
                pass
            else:
                Orders_replica  = values[:,1]
                Lengths_replica = values[:,2]
                Probs_replica   = values[:,4]/sum(values[:,4])
                Original_pack  = [[i,j] for i,j in zip(Lengths_replica,Probs_replica)]
                #? Create bootstrap groups 
                Lengths_groups = RETIS.BootstrapCollections(Original_pack)
                acf_dictionary = {k[0]:compute_ACF(k[1][:,0]) for k in Lengths_groups.items()}
                acf_array = np.array(list(acf_dictionary.values()))
                ACF_original = acf_dictionary[0]

                #? Calculate the confidence interval using percentiles of bootstrap values
                lower_percentile = (1.0 - Confidence_interval) / 2
                upper_percentile = 1 - lower_percentile
                ci_values = np.percentile(acf_array, [lower_percentile * 100, upper_percentile * 100], axis=0)

                #? Add replica ACF to plot
                Move_number = len(values)
                lag_range = range(1,Move_number)
                plt.plot(lag_range,ACF_original,linestyle='dashed',marker='^',fillstyle='none',label=key)
            
                if Move_number > Lenmax:
                    Lenmax = Move_number
                if min(ACF_original) < ACFmin:
                    ACFmin = min(ACF_original)
                if max(ACF_original) > ACFmax:
                    ACFmax = max(ACF_original)
                    
                ACF_dict[key]        = ACF_original
                Percentile_dict[key] = ci_values

                #? Select lag value to be within confidence interval
                LAG               = 0
                confidence_values = 0

                for lag,corv_value in enumerate(ACF_original):
                    if len(ci_values.shape) > 1:
                        low_limit = ci_values[0][lag]
                        up_limit  = ci_values[1][lag]
                    else:
                        low_limit = ci_values[0]
                        up_limit  = ci_values[1]
                    if low_limit <= corv_value <= up_limit:
                        LAG                = lag
                        confidence_values += 1
                        if confidence_values == Confidence_points:
                            break
                if LAG == 0:
                    Treshold     = 0.1                                          #? Arbitrarily selected limit
                    ACF_original = np.array(ACF_original)
                    if not np.isnan(ACF_original).all():
                        manual_value = np.where(ACF_original <= Treshold)[0] 
                        if len(manual_value) > 1:
                            LAG = manual_value[1]                               #? Second element also chosen arbitrarily
                        else:
                            LAG = 3
                    else: 
                        LAG = 3                                                 #? Super arbitrarly selected limit
                    # print(LAG)
                flog.write('  replica ' + str(key)+ ' |  '+str(LAG)+'\n')
                flog.write('  --------- + ----\n')
                Lag_elements = values[0::LAG]                                   #? Select every n-paths
                if key == 0:
                    Uncorrelated_basis.append(np.vstack(Lag_elements))
                else:
                    Uncorrelated_paths.append(np.vstack(Lag_elements))
        Uncorrelated_basis       = np.vstack(Uncorrelated_basis)
        Uncorrelated_basis[:,4] /= sum(Uncorrelated_basis[:,4])
        Uncorrelated_basis       = Uncorrelated_basis[:,[1,4]]
        Uncorrelated_paths       = np.vstack(Uncorrelated_paths)
        New_path_selection       = [Uncorrelated_basis,Uncorrelated_paths]
        #? Merged plot parameters --------------------------------------------------------------------------------- 
        plt.xlabel('lag', size=12)
        plt.ylabel('ACF(lag)', size=12)
        plt.legend(title='Replica',framealpha=0.9,edgecolor='grey',loc='center left', bbox_to_anchor=(1, 0.5))
        plt.xlim(0,Lenmax)
        plt.ylim(-1,1)
        plt.tight_layout()
        if Part == 0 or Part == False:
            name = str(Temperature) + 'K_ACF_Forward_A&B_process' if Direction == True else str(Temperature) + 'K_ACF_Backward_A&B_process'
        elif Part == 1 or Part == True:
            name = str(Temperature) + 'K_ACF_Forward_B&C_process' if Direction == True else str(Temperature) + 'K_ACF_Backward_B&C_process'
        name = 'ACF/' + name + '.pdf'
        plt.savefig(figures_path / name )
        plt.clf()
        plt.cla()
        plt.close()
        duration = timedelta(seconds=time.perf_counter()-starttime)
        flog.write('-- ACF calculated --\n')
        flog.write('   Time : ' + str(duration) + '\n')
        
        return ACF_dict, Percentile_dict, New_path_selection

    def get_detailed_uncertainties(kAB:float,kBA:float,I1:float,I2:float,I3:float,I4:float,dKAB:float,dKBA:float,dI1:float,dI2:float,dI3:float,dI4:float) -> tuple[float,float]:
        '''
        Compute the detailed uncertainties of the concentration of A and B
        Parameters
        ----------
            kAB: float, rate constant of the reaction A -> B
            kBA: float, rate constant of the reaction B -> A
            I1: float, integral of state A's probability density over state A
            I2: float, integral of state B's probability density over state A
            I3: float, integral of state A's probability density over state B
            I4: float, integral of state B's probability density over state B
            dKAB: float, uncertainty of kAB
            dKBA: float, uncertainty of kBA
            dI1: float, uncertainty of I1
            dI2: float, uncertainty of I2
            dI3: float, uncertainty of I3
            dI4: float, uncertainty of I4
        Returns
        -------
            dcA: float, uncertainty of constant A
            dcB: float, uncertainty of constant B
        '''
        
        #? Original cA definition
        num_o = kBA*I4 - kAB*I2
        den_o = kAB*(I1-I2) - kBA*(I3-I4)
        #? Derivatives respect to variables 
        den = den_o**2
        cA_kAB_num = -I2*den_o - (I1-I2)*num_o
        cA_kBA_num =  I4*den_o + (I3-I4)*num_o
        cA_I1_num  = -kAB*num_o
        cA_I2_num  = -kAB*den_o + kAB*num_o
        cA_I3_num  =  kBA*num_o
        cA_I4_num  =  kBA*den_o - kBA*num_o

        d_kAB = cA_kAB_num / den
        d_kBA = cA_kBA_num / den
        d_I1  = cA_I1_num / den
        d_I2  = cA_I2_num / den
        d_I3  = cA_I3_num / den
        d_I4  = cA_I4_num / den

        #? Uncertainties
        dcA = np.sqrt((d_kAB*dKAB)**2 + (d_kBA*dKBA)**2 + (d_I1*dI1)**2 + (d_I2*dI2)**2 + (d_I3*dI3)**2 + (d_I4*dI4)**2)
        dcB = dcA

        return dcA, dcB

#? ########################################################################################################
# mp.freeze_support()
# --------------------------------------
starttime_total = time.perf_counter() 
# ########################################################################################################
Tisa_path = pathlib.Path(__file__).parent.resolve()
parser = argparse.ArgumentParser(description='Stores the path of the input file')
parser.add_argument('--input_path','-in',type=str,action='store')
args = parser.parse_args()
# ########################################################################################################
#* Global variables =====================================================================================
input_path = pathlib.Path(args.input_path)
Input_data = RETIS.ReadInputFile(path=input_path)
# . Get simulation seeed ................................................................................
np.random.seed(Input_data['Seed'])

# .Figures output directory .............................................................................
figures_path = Input_data['Figures']
if not pathlib.Path(figures_path / 'ACF').exists():
    subprocess.run(["mkdir",figures_path/'ACF/'])
plt.style.use(Tisa_path/'Figures.mplstyle')

# .Define system limits and boundaries for simulation ...................................................
system_l    = {'In':Input_data['Start'],'Fn':Input_data['End'],'N':Input_data['N_inter']}
if Input_data['Ptype'] == 'Complete':
    Boundaries  = {'A':Input_data['B_A'],'Bl':Input_data['B_Bl'],'Bh':Input_data['B_Bh'],'C':Input_data['B_C']}
else:
    if not 'B_Bh' in Input_data.keys():
        Input_data['B_Bh'] = Input_data['End']
    Boundaries  = {'A':Input_data['B_A'],'Bl':Input_data['B_Bl'],'Bh':Input_data['B_Bh']}

k     = 8.617333262e-5
N     = Input_data['Atom_number']
Tempt = Input_data['Temperature']
# ########################################################################################################
if Input_data['Units'] == 'fs':
    Unit_conversion = 0.001
elif Input_data['Units'] == 'ps':
    Unit_conversion = 1
elif Input_data['Units'] == 'ns':
    Unit_conversion = 1000
# ########################################################################################################
#* Log files ============================================================================================
flog = open(input_path/'TISA.log','w')
data_files = [f for f in os.listdir(input_path) if 'Constants_data' in f]
log_files = [f for f in os.listdir(input_path) if 'TISA.log' in f]
if data_files:
    new_name = 'Constants_data.log_' + str(len(data_files)+1) 
    datalog = open(input_path/new_name,'w')
else:
    datalog = open(input_path/'Constants_data.log','w')
if log_files:
    new_name = 'TISA.log_' + str(len(log_files)+1) 
    flog = open(input_path/new_name,'w')
else:
    flog = open(input_path/'TISA.log','w')

CrossingProbabilitiesPlot = []
# ########################################################################################################
#* Part 1 ================================================================================================ 
flog.write('Analysis seed: ' + str(Input_data['Seed']) + '\n')
flog.write('\n')
flog.write('            Starting TIS analysis\n')
flog.write('============================================\n')
flog.write('============================================\n')
flog.write('                  _      ____   \n')
flog.write('                 / \    | __ )  \n')
flog.write('                / _ \   |  _ \  \n')
flog.write('               / ___ \  | |_) | \n')
flog.write('              /_/   \_\ |____/  \n')
flog.write('\n')
flog.flush()
if Input_data['Ptype'] == 'Complete':
    datalog.write('\n')
    datalog.write('First set of interfaces\n')
    datalog.write('\n')
    datalog.flush()
#? Initial values ------------------------------------------------------------------------------
paths       = [ f.path + '/' for f in os.scandir(Input_data['ProcessAB']) if f.is_dir()]
paths       = natsorted(paths)
Directions  = [True,False]
#? Vacancy-Cluster
Part        = 0 
initial     = Boundaries['A']
final       = Boundaries['Bl']
interfacesA = np.linspace(initial,final,10) 
interfacesB = np.linspace(1-interfacesA[-1],1-interfacesA[0],10)
interfaz    = [interfacesA, interfacesB]
#? Running the calculations-----------------------------------------------------------------------------
Process1_data = RETIS.Main(Path=paths,Direction=Directions,Temperature=Tempt,Part=Part,Interfaces=interfaz,
                    AtNum=N,System_limits=system_l,System_boundaries=Boundaries,FigurePath=figures_path)
#? Obtained data ----------------------------------------------------------------------------------------
kAB1s        = Process1_data['0_Rconstants']
kBA1s        = Process1_data['1_Rconstants']
Probof0in0_1 = Process1_data['0_ProbFirstState']
Probof0in1_1 = Process1_data['0_ProbSecondState']
Probof1in0_1 = Process1_data['1_ProbFirstState']
Probof1in1_1 = Process1_data['1_ProbSecondState']
PDensity0_1  = Process1_data['0_ProbDensity']
PDensity1_1  = Process1_data['1_ProbDensity']
# ? Get the average value and the corresponding error to obtain the probaility of the process
# .Averages .........................................................................
mean_kAB1s = np.mean(kAB1s)
mean_kBA1s = np.mean(kBA1s)
mean_Probof0in0_1 = np.mean(Probof0in0_1) 
mean_Probof0in1_1 = np.mean(Probof0in1_1)
mean_Probof1in0_1 = np.mean(Probof1in0_1)
mean_Probof1in1_1 = np.mean(Probof1in1_1)
mean_PDensity0_1 = [np.mean(np.array(PDensity0_1)[:,i]) for i in range(np.array(PDensity0_1).shape[1])]
mean_PDensity1_1 = [np.mean(np.array(PDensity1_1)[:,i]) for i in range(np.array(PDensity1_1).shape[1])]
# .Standard errors ...................................................................
sem_kAB1s = np.std(kAB1s)/np.sqrt(len(kAB1s))
sem_kBA1s = np.std(kBA1s)/np.sqrt(len(kBA1s))
sem_Probof0in0_1 = np.std(Probof0in0_1)/np.sqrt(len(Probof0in0_1))
sem_Probof0in1_1 = np.std(Probof0in1_1)/np.sqrt(len(Probof0in1_1))
sem_Probof1in0_1 = np.std(Probof1in0_1)/np.sqrt(len(Probof1in0_1))
sem_Probof1in1_1 = np.std(Probof1in1_1)/np.sqrt(len(Probof1in1_1))
arr_pd01 = np.array(PDensity0_1)
arr_pd11 = np.array(PDensity1_1)
sem_PDensity0_1 = np.std(arr_pd01,axis=0)/np.sqrt(len(PDensity0_1))
sem_PDensity1_1 = np.std(arr_pd11,axis=0)/np.sqrt(len(PDensity1_1))
#? Probability of process--------------------------------------------------------------------------------
Part1densities, Cconstants = RETIS.DetailedBalance(C1=mean_kAB1s,C2=mean_kBA1s,P11=mean_Probof0in0_1,P12=mean_Probof0in1_1,P21=mean_Probof1in0_1,
                                    P22=mean_Probof1in1_1,Pd0=mean_PDensity0_1,Pd1=mean_PDensity1_1)
dca, dcb                   = RETIS.get_detailed_uncertainties(kAB=mean_kAB1s,kBA=mean_kBA1s,I1=mean_Probof0in0_1,I2=mean_Probof0in1_1,I3=mean_Probof1in0_1,
                                                            I4=mean_Probof1in1_1,dKAB=sem_kAB1s,dKBA=sem_kBA1s,dI1=sem_Probof0in0_1,dI2=sem_Probof0in1_1,
                                                            dI3=sem_Probof1in0_1,dI4=sem_Probof1in1_1)
dPart1densities = [np.sqrt((mean_PDensity0_1[i]*dca)**2 + (mean_PDensity1_1[i]*dcb)**2 + (Cconstants['cA']*sem_PDensity0_1[i])**2 + (Cconstants['cB']*sem_PDensity1_1[i])**2) for i in range(len(mean_PDensity0_1))]
# .Detailed balance constants and uncertainties for file.................................................
a =  "%0.4f" % Cconstants['cA']
b =  "%0.4f" % Cconstants['cB']
sem_a_file = "%0.2e" % dca if RETIS.is_scientific_notation(dca) else "%0.ff" % dca
sem_b_file = "%0.2e" % dcb if RETIS.is_scientific_notation(dcb) else "%0.ff" % dcb
# .Combined density plot ................................................................................
Complete_interfaces, dx = np.linspace(system_l['In'],system_l['Fn'],system_l['N'], retstep=True)
plt.plot(Complete_interfaces,Part1densities)
plt.xlim(system_l['In'],system_l['Fn'])
plt.ylim(0,max(Part1densities))
plt.xlabel('Order parameter')
plt.ylabel('DoS')
namefig = str(Tempt) + '_CombinedDensityofStates_A&B_process.pdf'
plt.savefig(figures_path / namefig)
plt.clf()
plt.cla()
plt.close()
# .Combined and separated densities plot ...............................................................
plt.errorbar(Complete_interfaces,Part1densities,yerr=dPart1densities,label='c$_A$AB + c$_B$BA', fmt='--',elinewidth=0.6,alpha=0.65)
plt.errorbar(Complete_interfaces,Cconstants['cA']*np.array(mean_PDensity0_1),yerr=sem_PDensity0_1,label='c$_A$AB. c$_A$ = ' + str(a), fmt='--',elinewidth=0.6,alpha=0.65)
plt.errorbar(Complete_interfaces,Cconstants['cB']*np.array(mean_PDensity1_1),yerr=sem_PDensity1_1,label='c$_B$BA. c$_B$ = ' + str(b), fmt='--',elinewidth=0.6,alpha=0.65)
plt.xlim(system_l['In'],system_l['Fn'])
plt.ylim(0,max(([max(Part1densities),max(mean_PDensity0_1),max(mean_PDensity1_1)])))
plt.xlabel('Order parameter')
plt.ylabel('DoS')
plt.legend()
namefig = str(Tempt) + '_CombinedDensityofStates_A&B_process_allCurves.pdf'
plt.savefig(figures_path / namefig)
plt.clf()
plt.cla()
plt.close()
#? Write to file----------------------------------------------------------------------------------------
flog.write('============================================\n')
flog.write('Detailed balance constants\n')
flog.write('   cA:                            ' + str(Cconstants['cA']) + '\n')
flog.write('   cB:                            ' + str(Cconstants['cB']) + '\n')
flog.flush()

datalog.write('=======================================================\n')
datalog.write('Detailed balance constants\n')
datalog.write('cA:                               ' + str(a) + " +/- "+ str(sem_a_file) +'\n')
datalog.write('cB:                               ' + str(b) + " +/- "+ str(sem_b_file) + '\n')
datalog.flush()
# ########################################################################################################
if Input_data['Ptype'] == 'Complete':
    datalog.write('\n')
    datalog.write('#######################################################\n')
    datalog.write('#######################################################\n')
    datalog.write('\n')
    datalog.write('Second set of interfaces\n')
    datalog.write('\n')
    datalog.flush()
    #* Part 2 =============================================================================================== 
    flog.write('============================================\n')
    flog.write('                ____     ____  \n')
    flog.write('               | __ )   / ___| \n')
    flog.write('               |  _ \  | |     \n')
    flog.write('               | |_) | | |___  \n')
    flog.write('               |____/   \____| \n')
    flog.write('\n')
    flog.flush()
    #? Initial values ------------------------------------------------------------------------------
    paths = [ f.path + '/' for f in os.scandir(Input_data['ProcessBC']) if f.is_dir()]
    paths = natsorted(paths)
    Directions  = [True,False]
    #? Cluster-Void
    Part        = 1 
    initial     = Boundaries['Bh']
    final       = Boundaries['C']
    interfacesA = np.linspace(initial,final,10) 
    interfacesB = np.linspace(1-interfacesA[-1],1-interfacesA[0],10)
    interfaz    = [interfacesA, interfacesB]
    #? Running the calculations-----------------------------------------------------------------------------
    Process2_data = RETIS.Main(Path=paths,Direction=Directions,Temperature=Tempt,Part=Part,Interfaces=interfaz,
                        AtNum=N,System_limits=system_l,System_boundaries=Boundaries,FigurePath=figures_path)
    #? Obtained data ----------------------------------------------------------------------------------------
    kAB2s        = Process2_data['0_Rconstants']
    kBA2s        = Process2_data['1_Rconstants']
    Probof0in0_2 = Process2_data['0_ProbFirstState']
    Probof0in1_2 = Process2_data['0_ProbSecondState']
    Probof1in0_2 = Process2_data['1_ProbFirstState']
    Probof1in1_2 = Process2_data['1_ProbSecondState']
    PDensity0_2  = Process2_data['0_ProbDensity']
    PDensity1_2  = Process2_data['1_ProbDensity']
    # ? Get the average value and the corresponding error to obtain the probaility of the process
    # .Averages .........................................................................
    mean_kAB2s = np.mean(kAB2s)
    mean_kBA2s = np.mean(kBA2s)
    mean_Probof0in0_2 = np.mean(Probof0in0_2)
    mean_Probof0in1_2 = np.mean(Probof0in1_2)
    mean_Probof1in0_2 = np.mean(Probof1in0_2)
    mean_Probof1in1_2 = np.mean(Probof1in1_2)
    mean_PDensity0_2 = [np.mean(np.array(PDensity0_2)[:,i]) for i in range(np.array(PDensity0_2).shape[1])]
    mean_PDensity1_2 = [np.mean(np.array(PDensity1_2)[:,i]) for i in range(np.array(PDensity1_2).shape[1])]
    # .Standard errors ...................................................................
    sem_kAB2s = np.std(kAB2s)/np.sqrt(len(kAB2s))
    sem_kBA2s = np.std(kBA2s)/np.sqrt(len(kBA2s))
    sem_Probof0in0_2 = np.std(Probof0in0_2)/np.sqrt(len(Probof0in0_2))
    sem_Probof0in1_2 = np.std(Probof0in1_2)/np.sqrt(len(Probof0in1_2))
    sem_Probof1in0_2 = np.std(Probof1in0_2)/np.sqrt(len(Probof1in0_2))
    sem_Probof1in1_2 = np.std(Probof1in1_2)/np.sqrt(len(Probof1in1_2))
    arr_pd02 = np.array(PDensity0_2)
    arr_pd12 = np.array(PDensity1_2)
    sem_PDensity0_2 = np.std(arr_pd02,axis=0)/np.sqrt(len(PDensity0_2))
    sem_PDensity1_2 = np.std(arr_pd12,axis=0)/np.sqrt(len(PDensity1_2))
    #? Probability of process--------------------------------------------------------------------------------
    Part2densities, Cconstants2 = RETIS.DetailedBalance(C1=mean_kAB2s,C2=mean_kBA2s,P11=mean_Probof0in0_2,P12=mean_Probof0in1_2,P21=mean_Probof1in0_2,
                                        P22=mean_Probof1in1_2,Pd0=mean_PDensity0_2,Pd1=mean_PDensity1_2)
    dca2, dcb2                  = RETIS.get_detailed_uncertainties(kAB=mean_kAB2s,kBA=mean_kBA2s,I1=mean_Probof0in0_2,I2=mean_Probof0in1_2,I3=mean_Probof1in0_2,
                                                            I4=mean_Probof1in1_2,dKAB=sem_kAB2s,dKBA=sem_kBA2s,dI1=sem_Probof0in0_2,dI2=sem_Probof0in1_2,
                                                            dI3=sem_Probof1in0_2,dI4=sem_Probof1in1_2)
    dPart2densities = [np.sqrt((mean_PDensity0_2[i]*dca2)**2 + (mean_PDensity1_2[i]*dcb2)**2 + (Cconstants2['cA']*sem_PDensity0_2[i])**2 + (Cconstants2['cB']*sem_PDensity1_2[i])**2) for i in range(len(mean_PDensity0_2))]
    # .Detailed balance constants and uncertainties for file.......................................
    a2 =  "%0.4f" % Cconstants2['cA']
    b2 =  "%0.4f" % Cconstants2['cB']
    sem_a2_file = "%0.2e" % dca2 if RETIS.is_scientific_notation(dca2) else "%0.ff" % dca2
    sem_b2_file = "%0.2e" % dcb2 if RETIS.is_scientific_notation(dcb2) else "%0.ff" % dcb2
    plt.plot(Complete_interfaces,Part2densities, label = 'c$_B$BC + c$_C$CB')
    # .Combined density plot .............................................................
    plt.errorbar(Complete_interfaces,Part2densities,yerr=dPart2densities,label= 'c$_B$BC + c$_C$CB', fmt='--',elinewidth=0.96,alpha=0.65)
    plt.xlim(system_l['In'],system_l['Fn'])
    plt.ylim(0,max(Part2densities))
    plt.xlabel('Order parameter')
    plt.ylabel('DoS')
    namefig = str(Tempt) + '_CombinedDensityofStates_B&C_process.pdf'
    plt.savefig(figures_path / namefig)
    plt.clf()
    plt.cla()
    plt.close()
    # .Combined and separated densities plot .............................................
    plt.plot(Complete_interfaces,Cconstants2['cA']*np.array(mean_PDensity0_2),label='c$_B$BC. c$_B$ = ' + str(a2))
    plt.plot(Complete_interfaces,Cconstants2['cB']*np.array(mean_PDensity1_2),label='c$_C$CB. c$_C$ = ' + str(b2))
    plt.xlim(system_l['In'],system_l['Fn'])
    plt.ylim(0,max([max(Part2densities),max(mean_PDensity0_2),max(mean_PDensity1_2)]))
    plt.xlabel('Order parameter')
    plt.ylabel('DoS')
    plt.legend()
    namefig = str(Tempt) + '_CombinedDensityofStates_B&C_process_allCurves.pdf'
    plt.savefig(figures_path / namefig)
    plt.clf()
    plt.cla()
    plt.close()
    #? Write to file----------------------------------------------------------------------------------------
    flog.write('============================================\n')
    flog.write('Detailed balance constants\n')
    flog.write('   cA:                           '+ str(Cconstants2['cA'])+'\n')
    flog.write('   cB:                           '+ str(Cconstants2['cB'])+'\n')
    flog.flush()

    datalog.write('=======================================================\n')
    datalog.write('Detailed balance constants\n')
    datalog.write('cA:                               ' + str(a2) + " +/- "+ str(sem_a2_file) +'\n')
    datalog.write('cB:                               ' + str(b2) + " +/- "+ str(sem_b2_file) + '\n')
    datalog.flush()
    #* Probability density of complete process ===============================================================
    # The list Complete_interfaces is equal to the one in RETIS.ProbabilityDensity used in the calculation of the probability density 
    conditione_af = np.where(Complete_interfaces == Boundaries['A'])
    t_index_af    = conditione_af[0][0] if len(conditione_af[0]) > 0 else np.abs(Complete_interfaces - Boundaries['A']).argmin()
    conditione_cf = np.where(Complete_interfaces == Boundaries['C'])
    t_index_cf    = conditione_cf[0][0] if len(conditione_cf[0]) > 0 else np.abs(Complete_interfaces - Boundaries['C']).argmin()
    #? Final density data ----------------------------------------------------------------------------------------
    kAB_final    = mean_kAB2s*mean_kAB1s
    kBA_final    = mean_kBA2s*mean_kBA1s
    p_of_AB_in_A = np.trapz(Part1densities[:t_index_af+1], dx=dx)
    p_of_AB_in_C = np.trapz(Part1densities[t_index_cf:], dx=dx) 
    p_of_BC_in_A = np.trapz(Part2densities[:t_index_af+1], dx=dx) 
    p_of_BC_in_C = np.trapz(Part2densities[t_index_cf:], dx=dx)
    #. Uncertainties ----------------------------------------------------------------------------------------
    error_kAB2final = np.sqrt((sem_kAB1s*mean_kAB2s)**2 + (sem_kAB2s*mean_kAB1s)**2)
    error_kBA2final = np.sqrt((sem_kBA1s*mean_kBA2s)**2 + (sem_kBA2s*mean_kBA1s)**2)
    sem_p_of_AB_in_A = np.sqrt(np.sum((np.array(dPart1densities[:t_index_af+1])*dx)**2))
    sem_p_of_AB_in_C = np.sqrt(np.sum((np.array(dPart1densities[t_index_cf:])*dx)**2))
    sem_p_of_BC_in_A = np.sqrt(np.sum((np.array(dPart2densities[:t_index_af+1])*dx)**2))
    sem_p_of_BC_in_C = np.sqrt(np.sum((np.array(dPart2densities[t_index_cf:])*dx)**2))
    #? Final probability of process -------------------------------------------------------------------------
    final_density_collections, Cconstants_final = RETIS.DetailedBalance(C1=kAB_final,C2=kBA_final,P11=p_of_AB_in_A,P12=p_of_AB_in_C,
                                                            P21=p_of_BC_in_A,P22=p_of_BC_in_C,Pd0=Part1densities,Pd1=Part2densities)
    
    dca_final, dcb_final                        = RETIS.get_detailed_uncertainties(kAB=kAB_final,kBA=kBA_final,I1=p_of_AB_in_A,I2=p_of_AB_in_C,I3=p_of_BC_in_A,
                                                            I4=p_of_BC_in_C,dKAB=error_kAB2final,dKBA=error_kBA2final,dI1=sem_p_of_AB_in_A,dI2=sem_p_of_AB_in_C,
                                                            dI3=sem_p_of_BC_in_A,dI4=sem_p_of_BC_in_C)
    dfinal_densities = [np.sqrt((Part1densities[i]*dca_final)**2 + (Part2densities[i]*dcb_final)**2 + (Cconstants_final['cA']*dPart1densities[i])**2 + (Cconstants_final['cB']*dPart2densities[i])**2) for i in range(len(mean_PDensity0_2))]
    
else:
    final_density_collections = Part1densities
    dfinal_densities          = dPart1densities
    Cconstants_final          = Cconstants
# #########################################################################################################
#* Final detailed balance constants
datalog.write('\n')
datalog.write('#######################################################\n')
datalog.write('#######################################################\n')
datalog.write('Final merge constants\n')
datalog.write('If only AB process, final merge ctes == Part1 ctes\n')
datalog.write('\n')
datalog.flush()
af =  "%0.4f" % np.mean(Cconstants_final['cA']) if not RETIS.is_scientific_notation(np.mean(Cconstants_final['cA'])) else "%0.2e" % np.mean(Cconstants_final['cA'])
bf =  "%0.4f" % np.mean(Cconstants_final['cB']) if not RETIS.is_scientific_notation(np.mean(Cconstants_final['cB'])) else "%0.2e" % np.mean(Cconstants_final['cB'])
af_sem =  "%0.4f" % dca_final if not RETIS.is_scientific_notation(dca_final) else "%0.2e" % dca_final
bf_sem =  "%0.4f" % dcb_final if not RETIS.is_scientific_notation(dcb_final) else "%0.2e" % dcb_final
datalog.write('Detailed balance constants\n')
datalog.write('cA:                               ' + str(af) + " +/- "+ str(af_sem) +'\n')
datalog.write('cB:                               ' + str(bf) + " +/- "+ str(bf_sem) + '\n')
datalog.flush() 
#* Crossing probability per ensemble plot  =================================================================
Names = ['AB','BA','BC','CB']
for i,j in enumerate(CrossingProbabilitiesPlot):
    plt.plot(range(1,len(j)+1),j,marker='^',linestyle='dashed',label=Names[i],fillstyle='none',markersize='7')
plt.xlabel('Ensemble')
plt.ylabel('Crossing probability')
plt.legend(title='Process')
namefig = str(Tempt) +'K_CrossProbs_per_Ensemble.pdf'
plt.savefig(figures_path / namefig)
plt.clf()
plt.cla()
plt.close()
#? Mean-density plot --------------------------------------------------------------------------------------
plt.errorbar(Complete_interfaces,final_density_collections, yerr = dfinal_densities, fmt='--',elinewidth=0.96,alpha=0.65,marker='^',fillstyle='none',markersize=5)
plt.xlim(system_l['In'],system_l['Fn'])
plt.ylim(0,max(final_density_collections))
plt.xlabel('Order parameter')
plt.ylabel('DoS')
namefig = str(Tempt) + '_AverageDensityofStates_complete_process.pdf'
plt.savefig(figures_path / namefig)
plt.clf()
plt.cla()
plt.close()
#* Free energy  ===========================================================================================
#? Ignore log(0) warnings
warnings.filterwarnings('ignore')  
# ! Remember to change cycles of ACF to 300
Free_energy = RETIS.getFreeEnergy(final_density_collections,Rescale=True)     
error_Free_energy = (1 / final_density_collections)*dfinal_densities
#? Save final data into npy files -------------------------------------------------------------------------
# .Data saved in 1/kT units
if any(Input_data['OutFiles'] == x for x in ['yes','Yes','YES','y']):
    file_path = Input_data['FilePath']
    with open(file_path/'Mean_Fenergy.npy', 'wb') as f: np.save(f, np.array(Free_energy)); f.close()
    with open(file_path/'error_Fenergy.npy', 'wb') as f: np.save(f, np.array(error_Free_energy)); f.close()
# #########################################################################################################
#* Final plot  ============================================================================================
#? Formatting --------------------------------------------------------------------------------------------- 
#. Plot and axis names------------------------------------------------------------------------------------- 
fe_name = str(Tempt) +'K_Free_energy.pdf'
plt.ylabel('Free energy difference (eV)')
plt.xlabel('Order parameter')
#. X-axis limits ------------------------------------------------------------------------------------------
if not 'C' in Boundaries.keys():
    x_high_lim = Boundaries['Bl']+ 0.05
else:
    x_high_lim = Boundaries['C']
plt.xlim([system_l['In']+0.05,x_high_lim])
#. Y-axis limits ------------------------------------------------------------------------------------------
f_max = max(np.nan_to_num(Free_energy,nan=0.0,posinf=0.0,neginf=0.0))
ymax = 0.5 
plt.ylim(0,ymax)
#. Hatch and labels for stable states ---------------------------------------------------------------------
if Input_data['StableStates'] == 'True':
    #? Hatch to fill stable states ------------------------------------------------------------------------
    plt.fill_between(np.linspace(0,Boundaries['A'],10), 0, 20, hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0,)
    plt.fill_between(np.linspace(Boundaries['Bl'],Boundaries['Bh'],10), 0, 20, alpha=1,hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0)
    #? Text box -------------------------------------------------------------------------------------------
    plt.text(Boundaries['A'] - 0.01, ymax-0.2, '\n'.join('Vacancies'), va='top', fontsize=11,backgroundcolor='white').set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
    plt.text(Boundaries['Bl'] + 0.01, ymax-0.2, '\n'.join('Void'), va='top', fontsize=11).set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
    if len(Boundaries.keys()) > 4:
        plt.fill_between(np.linspace(Boundaries['C'],0.43,10), 0, 20, alpha=1,hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0)
        #? Text box ---------------------------------------------------------------------------------------
        plt.text(Boundaries['C'] - 0.01, ymax-0.5 , '\n'.join('Void'), va='top', fontsize=11).set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
#. Plot the energy ---------------------------------------------------------------------------------------- 
if Input_data['PlotType'] == 'Marker' or Input_data['PlotType'] == 'marker' or Input_data['PlotType'] == 'MARKER':
    #? Default. Increase value of multiplo to remove points for better visibility of error bars
    multiplo              = 1
    Free_energy           = [Free_energy[i]*(k*Tempt) for i in range(len(Free_energy)) if i%multiplo == 0]
    error_Free_energy     = [error_Free_energy[i]*(k*Tempt) for i in range(len(error_Free_energy)) if i%multiplo == 0 ]
    Complete_interfaces   = [Complete_interfaces[i] for i in range(len(Complete_interfaces)) if i%multiplo == 0 ]
    plt.errorbar(Complete_interfaces, Free_energy,yerr = error_Free_energy, fmt='',elinewidth=0.96,ecolor='#006BA4',marker='8',markersize=5)
elif Input_data['PlotType'] == 'Line' or Input_data['PlotType'] == 'line' or Input_data['PlotType'] == 'LINE':
    plt.errorbar(Complete_interfaces,Free_energy*(k*Tempt),yerr=error_Free_energy*(k*Tempt),elinewidth=0.96,alpha=0.96,ecolor='steelblue',color='b',fmt='none')
#. Save figure -------------------------------------------------------------------------------------------- 
plt.tight_layout()
plt.savefig(figures_path / fe_name)
#* Print total wall time and close log files ============================================================== 
duration_total = timedelta(seconds=time.perf_counter()-starttime_total)

flog.write('============================================\n')
flog.write('TIS analysis completed.\n')
flog.write('   Total calculation time :' +  str(duration_total) +'\n')
flog.write('\n')
flog.flush()
flog.close()

datalog.flush()
datalog.close()
