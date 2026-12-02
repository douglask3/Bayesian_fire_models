import sys
sys.path.append('libs/')
sys.path.append('../..')
sys.path.append('../../libs/')
sys.path.append('src/evaluate/')

import numpy as np
from namelist_functions import *
from evaluate import *

def call_lim_eval(training_namelist, control_run_name, extra_params = None, run_only = True, 
                  test_eg_cube = False, yay = None, hyper = False, *args, **kw):
    
    return evaluate_MaxEnt_model_from_namelist(training_namelist,
                                               run_only = run_only, 
                                               control_run_name = control_run_name,
                                               extra_params = extra_params, 
                                               test_eg_cube = test_eg_cube, 
                                               hyper = hyper, *args, **kw)

def set_vars_to_medium(controlID, X, invert = False):
    if isinstance(controlID, int):
        controlID = [controlID]
   
    if invert:
        controlID = [i for i in range(X.shape[1]) if i not in set([1,12])]
    for id in controlID:
        X[:,id] = np.percentile(X, 0.5)
    return X

def Standard_limitation(training_namelist, controlID, name, control_direction, 
                        by_variable = False, *args, **kws):  
    if  by_variable:
        kws['X'] = set_vars_to_medium(controlID, kws['X'], True)
        extra_params = None
    else:  
        control_Directioni = np.array(control_direction.copy())
        control_Directioni[:] = 0.0
        control_Directioni[controlID] = control_direction[controlID]
    
        extra_params = {"control_Direction": control_Directioni}
    
    return call_lim_eval(training_namelist, name + '/Standard', extra_params, *args, **kws)


def Without_limitation(training_namelist, controlID, name, control_direction, 
                      by_variable = False, *args, **kws):   
    if  by_variable:
        kws['X'] = set_vars_to_medium(controlID, kws['X'])
        extra_params = None
    else:
        control_Directioni = np.array(control_direction.copy())
        control_Directioni[controlID] = 0.0
        extra_params = {"control_Direction": control_Directioni}
    
    return call_lim_eval(training_namelist, name + '/Without', extra_params, 
                         *args, **kws)

def Potential_limitation(training_namelist, controlID, name, control_direction, *args, **kws):  
    info = read_variables_from_namelist(training_namelist) 
    
    Others = Without_limitation(training_namelist, controlID, name, control_direction,
                              *args, **kws)
    
    Control = call_lim_eval(training_namelist, name + '/non_Stochastic', *args, **kws)
    
    def for_realization(r):
        print(Control)
        
        ens_no = Control.coord('realization').points[r]
        filename = info['dir_outputs'] + '/samples/' + \
                   info['filename_out'] + '/' + name + \
                   '/Potential/'
        makeDir(filename) 
        filename = filename  + 'sample-pred' + str(ens_no) + '.nc'
        #if os.path.exists(filename):
        #    return iris.load_cube(filename)
        
        out = Others[r] - Control[r]
        iris.save(out, filename)
        return out
    
    outs = [for_realization(r) for r in range(Control.shape[0])]
    outs = iris.cube.CubeList(outs).merge_cube()
    
    return  outs


def Potential_climateology_limitation(training_namelist, controlID, name, control_direction, 
                                      *args, **kws):   
    
    info = read_variables_from_namelist(training_namelist) 
    Control = Standard_limitation(training_namelist, controlID, name, control_direction,
                                  *args, **kws)[0]   

    Others = Without_limitation(training_namelist, controlID, 
                                name, control_direction,*args, **kws)[0]   

    def for_realization(r):
        ens_no = Control.coord('realization').points[r]
        filename = info['dir_outputs'] + '/samples/' + \
                   info['filename_out'] + '/' + name + \
                   '/Potential_climatology/'
        makeDir(filename) 
        filename = filename  + 'sample-pred' + str(ens_no) + '.nc'
        if os.path.exists(filename):
            return iris.load_cube(filename)

        anomaly_cube = Control[r].copy()
        Climateology = anomaly_cube.aggregated_by('month', iris.analysis.MEAN)
        for month in range(1, 13):
            # Make a mask for the current month
            month_mask = anomaly_cube.coord('month').points == month
            
            # Get climatology slice for this month
            clim_slice = Climateology.extract(iris.Constraint(month=month))
            
            # Subtract climatology from all matching time steps
            anomaly_cube.data[month_mask, :] -= clim_slice.data[None, :, :]
     
        out = anomaly_cube * Others[r]
        iris.save(out, filename)
        return out
    
    outs = [for_realization(r) for r in range(Control.shape[0])]
    outs = iris.cube.CubeList(outs).merge_cube()
    
    return outs

 
def Sensitivity_limitation(training_namelist, controlID, name, control_direction, 
                           by_variable = False, *args, **kws):   
    
    info = read_variables_from_namelist(training_namelist) 
    if by_variable:
        if isinstance(controlID, int):
            controlID = [controlID]
        for id in controlID:
            kws['X'][:,id] *= 1.01
        extra_params =  None
    else:
        control_Directioni = np.array(control_direction.copy())
        control_Directioni[controlID] *= 1.01
        extra_params = {"control_Direction": control_Directioni}

    Plus = call_lim_eval(training_namelist, name + '/Plus1pc_', extra_params,  *args, **kws)
    if by_variable:
        for id in controlID:
            kws['X'][:,id] /= (1.01 * 1.01)
    else:
        control_Directioni[controlID] /= (1.01 * 1.01)
        extra_params = {"control_Direction": control_Directioni}

    Minus = call_lim_eval(training_namelist, name + '/Minus1pc_', extra_params, *args, **kws)

    def for_realization(r):
        ens_no = Plus.coord('realization').points[r]
        filename = info['dir_outputs'] + '/samples/' + \
                   info['filename_out'] + '/' + name + \
                   '/Sensitivity/'
        makeDir(filename) 
        filename = filename  + 'sample-pred' + str(ens_no) + '.nc'
        if os.path.exists(filename):
            return iris.load_cube(filename)
        
        out = Plus[r] - Minus[r]
        iris.save(out, filename)
        return out
    
    outs = [for_realization(r) for r in range(Plus.shape[0])]
    
    outs = iris.cube.CubeList(outs).merge_cube()
    return outs

