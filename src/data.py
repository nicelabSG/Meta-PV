import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import datetime 

import random

import warnings
warnings.filterwarnings('ignore')


def load_PV_data(file_name):
    """
     args : 
         file_name : 파일명
     return : input 과 target이 포함된 dataframe
    """
    df = pd.read_csv(f"data/"+file_name)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    
    return df

RANDOM_SEED = 21

def set_seed():
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)


def data_preprocessing(region, end_time, file_split_lists, day_steps, output_csv_list):
    """
     args :     
        region : "WEST" or "EAST"
        end_time : train time, test time slice by end_time for meta_learning (e.g '2006-10')
        file_split_lists : [train_file_list, valid_file_list, test_file_list]
        day_steps : 과거 day_steps 만큼의 데이터
        output_csv_list : [train.csv, validation.csv, test.csv]
    return : "data" 폴더에 train/validation/test 전처리된 csv 파일 생성
    """
    
    set_seed()
    
    if region == 'EAST':
        data_folder_name = "merge_pv_hj_(al_nc_ok_sc_tx-east_ct_de_ar_li_ia_ks_in_la_ky_mi_ny_pa_va_ma_ne_md_oh_nj_sd-east)"
    
    if region == 'WEST':
        data_folder_name = "merge_pv_hj_(ca_co_nm_or_az_nv_ut_wa_mt_sd_tx_id_wy)"
    
    train_file_list, valid_file_list, test_file_list = file_split_lists[0], file_split_lists[1], file_split_lists[2]
    train_csv, val_csv, test_csv = output_csv_list[0], output_csv_list[1], output_csv_list[2]
  
    # train task 정의
    print(f"train task's preprocessing start ...")
    df_train = pd.DataFrame()
    for idx, file_name in enumerate(train_file_list):

        df_input_target_temp = pd.DataFrame()
        # WEST / EAST
        data = pd.read_csv(f'data_usa/{data_folder_name}/{file_name}')
        data = data.rename(columns={'LocalTime' : 'Date'})
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.set_index('Date')

        # preprocessing I : normalization 진행 scailing
        capacity = int(file_name.split('_')[5][:-2])
        scaled_data = data/capacity

        # preprocessing II : 1시간 평균값으로 정리
        scaled_data = scaled_data.resample("1H").mean()    

        # preprocessing III : *time-slice* 
        scaled_data = scaled_data[:end_time]

        # preprocessing IV : intput 과 target 구분 
        df_input_temp = pd.DataFrame()

        day_steps = 7 
        for step in np.arange(day_steps*24):
            time_columns = [f"{i}_(t-{step+1})" for i in scaled_data.columns]
            scaled_data_temp = scaled_data.copy()
            scaled_data_temp = scaled_data_temp.shift(+(step+1))
            scaled_data_temp.columns = time_columns
            df_input_temp = pd.concat([df_input_temp, scaled_data_temp], axis=1)

        df_target_temp = pd.DataFrame()

        for step in np.arange(24):

            scaled_data_temp = scaled_data.copy()

            if step == 0:
                time_columns = [f"{i}_(t)" for i in scaled_data.columns]
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)
            else:
                time_columns = [f"{i}_(t+{step})" for i in scaled_data.columns]
                scaled_data_temp = scaled_data_temp.shift(-(step+1))
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)

        # input 과 target 병합
        df_input_target_temp = pd.concat([df_input_temp, df_target_temp], axis=1)
        df_input_target_temp['task_id'] = idx

        # 0시 기준으로 필터링된 데이터
        df_input_target_temp = df_input_target_temp[df_input_target_temp.index.strftime("%H") == "00"]

        # df_train = df_train.append(df_input_target_temp)
        df_train = pd.concat([df_train, df_input_target_temp], ignore_index=True)
        
        print(f"idx : {idx}, file_name : {file_name}, capacity : {capacity}")
    
    df_train = df_train.dropna()
    df_train.to_csv(f"data/"+train_csv)
    print(f"train task's preprocessing finished!")
    
    
    # validation task 정의
    print(f"validation task's preprocessing start ...")    
    df_valid = pd.DataFrame()
    for idx, file_name in enumerate(valid_file_list):

        df_input_target_temp = pd.DataFrame()

        data = pd.read_csv(f'data_usa/{data_folder_name}/{file_name}')
        data = data.rename(columns={'LocalTime' : 'Date'})
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.set_index('Date')

        # preprocessing I : normalization 진행 scailing
        capacity = int(file_name.split('_')[5][:-2])
        scaled_data = data/capacity

        # preprocessing II : 1시간 평균값으로 정리
        scaled_data = scaled_data.resample("1H").mean()    

        # preprocessing III : *time-slice* 
        scaled_data = scaled_data[:end_time]

        # preprocessing IV : intput 과 target 구분 
        df_input_temp = pd.DataFrame()

        day_steps = 7 
        for step in np.arange(day_steps*24):
            time_columns = [f"{i}_(t-{step+1})" for i in scaled_data.columns]
            scaled_data_temp = scaled_data.copy()
            scaled_data_temp = scaled_data_temp.shift(+(step+1))
            scaled_data_temp.columns = time_columns
            df_input_temp = pd.concat([df_input_temp, scaled_data_temp], axis=1)

        df_target_temp = pd.DataFrame()

        for step in np.arange(24):

            scaled_data_temp = scaled_data.copy()

            if step == 0:
                time_columns = [f"{i}_(t)" for i in scaled_data.columns]
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)
            else:
                time_columns = [f"{i}_(t+{step})" for i in scaled_data.columns]
                scaled_data_temp = scaled_data_temp.shift(-(step+1))
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)

        # input 과 target 병합
        df_input_target_temp = pd.concat([df_input_temp, df_target_temp], axis=1)
        df_input_target_temp['task_id'] = idx

        # 0시 기준으로 필터링된 데이터
        df_input_target_temp = df_input_target_temp[df_input_target_temp.index.strftime("%H") == "00"]

        # df_valid = df_valid.append(df_input_target_temp)
        df_valid = pd.concat([df_valid, df_input_target_temp], ignore_index=True)
        print(f"idx : {idx}, file_name : {file_name}, capacity : {capacity}")
    
    df_valid = df_valid.dropna()
    df_valid.to_csv(f"data/"+val_csv)
    print(f"validation task's preprocessing finished!")
    

    # test task 정의
    print(f"test task's preprocessing start ...")    
    df_test = pd.DataFrame()
    for idx, file_name in enumerate(test_file_list):

        df_input_target_temp = pd.DataFrame()

        data = pd.read_csv(f'data_usa/{data_folder_name}/{file_name}')
        data = data.rename(columns={'LocalTime' : 'Date'})
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.set_index('Date')

        # preprocessing I : normalization 진행 scailing
        capacity = int(file_name.split('_')[5][:-2])
        scaled_data = data/capacity

        # preprocessing II : 1시간 평균값으로 정리
        scaled_data = scaled_data.resample("1H").mean()    

        # preprocessing III : *time-slice* 
        end_time_minus_month = str(pd.to_datetime(end_time) - datetime.timedelta(days=30))
        scaled_data = scaled_data[end_time_minus_month:]

        # preprocessing IV : intput 과 target 구분 
        df_input_temp = pd.DataFrame()

        day_steps = 7
        
        for step in np.arange(day_steps*24):
            time_columns = [f"{i}_(t-{step+1})" for i in scaled_data.columns]
            scaled_data_temp = scaled_data.copy()
            scaled_data_temp = scaled_data_temp.shift(+(step+1))
            scaled_data_temp.columns = time_columns
            df_input_temp = pd.concat([df_input_temp, scaled_data_temp], axis=1)

        df_target_temp = pd.DataFrame()

        for step in np.arange(24):

            scaled_data_temp = scaled_data.copy()

            if step == 0:
                time_columns = [f"{i}_(t)" for i in scaled_data.columns]
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)
            else:
                time_columns = [f"{i}_(t+{step})" for i in scaled_data.columns]
                scaled_data_temp = scaled_data_temp.shift(-(step+1))
                scaled_data_temp.columns = time_columns
                df_target_temp = pd.concat([df_target_temp, scaled_data_temp], axis=1)

        # input 과 target 병합
        df_input_target_temp = pd.concat([df_input_temp, df_target_temp], axis=1)
        df_input_target_temp['task_id'] = idx

        # 0시 기준으로 필터링된 데이터
        df_input_target_temp = df_input_target_temp[df_input_target_temp.index.strftime("%H") == "00"]    

        #df_test = df_test.append(df_input_target_temp)
        df_test = pd.concat([df_test, df_input_target_temp], ignore_index=True)
        print(f"idx : {idx}, file_name : {file_name}, capacity : {capacity}")    
    
    df_test = df_test.dropna()
    df_test.to_csv(f"data/"+test_csv) 
    print(f"test task's preprocessing finished!")
    
    return None