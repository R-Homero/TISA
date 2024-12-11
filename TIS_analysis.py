# Description: This script is used to analyze the results obtained by running a TIS simulations using pyRETIS and LAMMPS. 
#              Only one argument is necessary: the input file path, which is parsed. The script runs the analysis using
#              the reTIS class in the TISA module using a parallel implementation. 
#              The analysis is done in two parts: the first part analyzes the crossing probabilities of the vacancy-cluster 
#              process, and the second analyzes the crossing probabilities of the cluster-vacancy process. The analysis is 
#              done for the forward and backward directions. The crossing probabilities are calculated for each ensemble and
#              the mean density of the process is calculated. The final rate constants and detailed balance constants and the
#              free energy profile are calculated using the mean density of the process. The uncertainties are calculated using
#              the standard error of the mean.
# Author: Homero Reyes
# Date: 2024-06-06

import sys
import pathlib
current_path = pathlib.Path(__file__).parent.resolve()
if '/home/hreyesp1' in str(current_path.parent):
    sys.path.append('/home/hreyesp1/Python_classes')
else:
    sys.path.append('/Users/homeroreyes/Documents/JHU/Python_classes')
from decimal    import *
from datetime   import timedelta
from RTiS.TISA  import reTIS
import numpy    as np
import time
import warnings
import argparse

if __name__ == '__main__':
    #. ########################################################################################################
    #* Main code ==============================================================================================
    starttime_total = time.perf_counter() 

    #. ######################################################################################################
    parser = argparse.ArgumentParser(description='Stores the path of the input file')
    parser.add_argument('--input_path','-in',type=str,action='store')
    args   = parser.parse_args()

    #. ########################################################################################################
    #* Global variables =====================================================================================
    input_path = pathlib.Path(args.input_path)
    retis      = reTIS(input_path)

    #. ########################################################################################################
    #* Get simulation seeed ...................................................................................
    np.random.seed(retis.seed)

    #. ########################################################################################################
    #* Grab parameters to run parallel analysis =============================================================== 
    parameters  = retis.get_Main_parameters()
    
    #* Parallel implementation ................................................................................ 
    outdata = retis.parallelizer(Function=retis.Main,fileNames=parameters)
    #? Vacancy-cluster data ----------------------------------------------------------------------------------- 
    densities, constants, ks, cp_list1, boot1    = outdata[0]
    Part1densities, dPart1densities              = densities[:,0], densities[:,1]
    Cconstants, dca, dcb                         = constants
    mean_kAB1s, sem_kAB1s, mean_kBA1s, sem_kBA1s = ks
    #? Cluster-Void data -------------------------------------------------------------------------------------- 
    densities2, constants2, ks2, cp_list2, boot2 = outdata[1]
    Part2densities, dPart2densities              = densities2[:,0], densities2[:,1]
    Cconstants2, dca2, dcb2                      = constants2[0], constants2[1], constants2[2]
    mean_kAB2s, sem_kAB2s, mean_kBA2s, sem_kBA2s = ks2
    #? All crossing probabilities ------------------------------------------------------------------------------ 
    CP_list = cp_list1 + cp_list2

    #. ########################################################################################################
    #* Probability density of complete process ===============================================================
    t_index_af = retis.interfaz_index_finder(retis.System_boundaries['A'])
    t_index_cf = retis.interfaz_index_finder(retis.System_boundaries['C'])

    if any(retis.read_input['Uncertainty'] == x for x in ['bootstrap','Bootstrap']):
        Part1densities,kAB1s, kBA1s = boot1[0], np.array(boot1[2]), np.array(boot1[3])
        Part2densities,kAB2s, kBA2s = boot2[0], np.array(boot2[2]), np.array(boot2[3])
        #? Final density data ----------------------------------------------------------------------------------------
        kAB_final    = [kAB2s[key]*kAB1s[key] for key in range(len(kAB1s))]
        kBA_final    = [kBA2s[key]*kBA1s[key] for key in range(len(kBA2s))]
        p_of_AB_in_A = [np.trapz(Part1densities[key][:t_index_af+1], dx=retis.dx) for key in Part1densities.keys()]
        p_of_AB_in_C = [np.trapz(Part1densities[key][t_index_cf:], dx=retis.dx) for key in Part1densities.keys()]
        p_of_BC_in_A = [np.trapz(Part2densities[key][:t_index_af+1], dx=retis.dx) for key in Part2densities.keys()]
        p_of_BC_in_C = [np.trapz(Part2densities[key][t_index_cf:], dx=retis.dx)for key in Part2densities.keys()]
        #? Final probability density merge -------------------------------------------------------------------------
        final_density_collections, Cconstants_final = retis.DetailedBalance(C1=kAB_final,C2=kBA_final,P11=p_of_AB_in_A,P12=p_of_AB_in_C,
                                                            P21=p_of_BC_in_A,P22=p_of_BC_in_C,Pd0=Part1densities,Pd1=Part2densities)
        final_density_collections_list = [final_density_collections[key] for key in final_density_collections.keys()]
        final_density_collections = np.mean(final_density_collections_list,axis=0)
        dfinal_densities          = np.std(final_density_collections_list,axis=0)
        #? Uncertainties -------------------------------------------------------------------------------------------
        kAB_final      = np.mean(kAB_final)
        kBA_final      = np.mean(kBA_final)
        error_kABfinal = np.std(kAB_final)
        error_kBAfinal = np.std(kBA_final)
        cA_final       = np.mean(Cconstants_final['cA'])
        cB_final       = np.mean(Cconstants_final['cB'])
        dca_final      = np.std(Cconstants_final['cA'])    
        dcb_final      = np.std(Cconstants_final['cB'])
    elif any(retis.read_input['Uncertainty'] == x for x in ['weighted','Weighted']):
        #? Weighted average ----------------------------------------------------------------------------------------
        density_weights  = retis.get_weighted_uncertainty(dPart1densities,dPart2densities)
        dPart1densities[t_index_af:t_index_cf+1] = density_weights[t_index_af:t_index_cf+1]
        dPart2densities[t_index_af:t_index_cf+1] = density_weights[t_index_af:t_index_cf+1]
        #? Final density data ----------------------------------------------------------------------------------------
        kAB_final     = mean_kAB2s*mean_kAB1s
        kBA_final     = mean_kBA2s*mean_kBA1s
        p_of_AB_in_A  = np.trapz(Part1densities[:t_index_af+1], dx=retis.dx)
        p_of_AB_in_C  = np.trapz(Part1densities[t_index_cf:], dx=retis.dx) 
        p_of_BC_in_A  = np.trapz(Part2densities[:t_index_af+1], dx=retis.dx) 
        p_of_BC_in_C  = np.trapz(Part2densities[t_index_cf:], dx=retis.dx)
        #? Uncertainties -------------------------------------------------------------------------------------------
        error_kABfinal   = np.sqrt((sem_kAB1s*mean_kAB2s)**2 + (sem_kAB2s*mean_kAB1s)**2)
        error_kBAfinal   = np.sqrt((sem_kBA1s*mean_kBA2s)**2 + (sem_kBA2s*mean_kBA1s)**2)
        sem_p_of_AB_in_A = np.sqrt(np.sum((np.array(dPart1densities[:t_index_af+1])*retis.dx)**2))
        sem_p_of_AB_in_C = np.sqrt(np.sum((np.array(dPart1densities[t_index_cf:])*retis.dx)**2))
        sem_p_of_BC_in_A = np.sqrt(np.sum((np.array(dPart2densities[:t_index_af+1])*retis.dx)**2))
        sem_p_of_BC_in_C = np.sqrt(np.sum((np.array(dPart2densities[t_index_cf:])*retis.dx)**2))
        #? Final probability density merge -------------------------------------------------------------------------
        final_density_collections, Cconstants_final = retis.DetailedBalance(C1=kAB_final,C2=kBA_final,P11=p_of_AB_in_A,P12=p_of_AB_in_C,
                                                            P21=p_of_BC_in_A,P22=p_of_BC_in_C,Pd0=Part1densities,Pd1=Part2densities)
        dca_final, dcb_final                        = retis.get_uncertainties(kAB=kAB_final,kBA=kBA_final,I1=p_of_AB_in_A,I2=p_of_AB_in_C,I3=p_of_BC_in_A,
                                                                I4=p_of_BC_in_C,dKAB=error_kABfinal,dKBA=error_kBAfinal,dI1=sem_p_of_AB_in_A,dI2=sem_p_of_AB_in_C,
                                                                dI3=sem_p_of_BC_in_A,dI4=sem_p_of_BC_in_C)
        dfinal_densities = [np.sqrt((Part1densities[i]*dca_final)**2 + (Part2densities[i]*dcb_final)**2 + (Cconstants_final['cA']*dPart1densities[i])**2 + (Cconstants_final['cB']*dPart2densities[i])**2) for i in range(len(final_density_collections))] 
        cA_final = np.mean(Cconstants_final['cA'])
        cB_final = np.mean(Cconstants_final['cB'])
    
    #. ########################################################################################################
    #? Final detailed balance constants and uncertainties ------------------------------------------------------
    af           = retis.do_fileFormat(cA_final)
    bf           = retis.do_fileFormat(cB_final)
    rcte_AB_f    = retis.do_fileFormat(kAB_final)
    rcte_BA_f    = retis.do_fileFormat(kBA_final)
    rcte_tot_f   = retis.do_fileFormat(kAB_final + kBA_final)
    af_sem       = retis.do_fileFormat(dca_final)
    bf_sem       = retis.do_fileFormat(dcb_final)
    AB_rcte_err  = retis.do_fileFormat(error_kABfinal)
    BA_rcte_err  = retis.do_fileFormat(error_kBAfinal)
    tot_rcte_err = retis.do_fileFormat(np.sqrt(error_kABfinal**2 + error_kBAfinal**2))
    
    data_final, constants_final_log = retis.log_files(log_name='Tisa.log',data_name='Constants.log')
    constants_final_log.write('Rate constant AB                  ' + str(rcte_AB_f) + " +/- " + str(AB_rcte_err) +'\n')
    constants_final_log.write('Rate constant BA                  ' + str(rcte_BA_f) + " +/- " + str(BA_rcte_err) +'\n')
    constants_final_log.write('Total rate constant               ' + str(rcte_tot_f) + " +/- " + str(tot_rcte_err) +'\n')
    constants_final_log.write('cA:                               ' + str(af) + " +/- "+ str(af_sem) +'\n')
    constants_final_log.write('cB:                               ' + str(bf) + " +/- "+ str(bf_sem) + '\n')
    constants_final_log.flush() 
    
    ##. #########################################################################################################
    #* Crossing probability per ensemble plot  =================================================================
    retis.do_crossProb_plot(CP_list)
    #* Mean-density plot --------------------------------------------------------------------------------------
    retis.do_avgDensity_plot(final_density_collections,dfinal_densities)
    
    #. #########################################################################################################
    #* Free energy  ===========================================================================================
    #? Ignore log(0) warnings
    warnings.filterwarnings('ignore')  
    Free_energy = retis.get_free_energy(final_density_collections,Rescale=True)     
    error_Free_energy = (1 / final_density_collections)*dfinal_densities
    #? Final energy plot  =====================================================================================
    retis.do_freeEnergy_plot(Free_energy,error_Free_energy)
    
    #. ########################################################################################################
    #? Save final data into npy files -------------------------------------------------------------------------
    #? Data saved in 1/kT units
    if any(retis.read_input['OutFiles'] == x for x in ['yes','Yes','YES','y']):
        with open(retis.OutPath/'Mean_Fenergy.npy', 'wb') as f: np.save(f, np.array(Free_energy)); f.close()
        with open(retis.OutPath/'error_Fenergy.npy', 'wb') as f: np.save(f, np.array(error_Free_energy)); f.close()
        with open(retis.OutPath/'Final_probability_density.npy', 'wb') as f: np.save(f, np.array(final_density_collections)); f.close()
        with open(retis.OutPath/'error_probability_density.npy', 'wb') as f: np.save(f, np.array(dfinal_densities)); f.close()

    #. ########################################################################################################
    #* Print total wall time and close log files ============================================================== 
    duration_total = timedelta(seconds=time.perf_counter()-starttime_total)

    data_final.write('============================================\n')
    data_final.write('TIS analysis completed.\n')
    data_final.write('   Total calculation time :' +  str(duration_total) +'\n')
    data_final.write('\n')
    data_final.flush()
    data_final.close()

    constants_final_log.flush()
    constants_final_log.close()

    retis.do_compact_files(Name='Tisa.log',Out_name='TISA.log')
    retis.do_compact_files(Name='Constants.log',Out_name='Constants_data.log')