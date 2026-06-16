#%%

import streamlit as st

import streamlit.components.v1 as components

import os

os.environ['NUMEXPR_MAX_THREADS'] = '16'

os.environ['NUMEXPR_NUM_THREADS'] = '16'

import numexpr as ne

import pickle

import pandas as pd

import lime

import lime.lime_tabular

import base64

import pathlib

from PIL import Image

from datetime import date

import numpy as np

import plotly.express as px

import plotly.figure_factory as ff

import plotly.graph_objects as go

from datetime import datetime

import math

from time import sleep

from sklearn.metrics import precision_recall_curve

from numpy import argmax

from fileInput import *

from amortization_table import *

from prediction import *

from predictor import *

from antonFigures import *

from IPython.display import display

import shap

from shutil import copyfile

import sklearn

 

###########################################################################################

# macOS Parameters

# mlmodel     = '/Users/aeid/!CIDRE/Scoring/pkl/clf_RF_del_s_re.pkl'

# explData    = '/Users/aeid/!CIDRE/Scoring/pkl/X_test_re.csv'

# yTestData   = '/Users/aeid/!CIDRE/Scoring/pkl/y_test'

# tagAddress  = '/Users/aeid/!CIDRE/Scoring/pkl/tags/tag_'

# lgdAddress  = '/Users/aeid/!CIDRE/server/appData/lgd.csv'

# logAddress  = '/Users/aeid/!CIDRE/Scoring/pkl/logs/'

# figAddress  = '/Users/aeid/!CIDRE/Scoring/pkl/figs/CC_'

# delFile     = '/Users/aeid/!CIDRE/server/appData/del_assignment_2.csv'

# delImpFile  = '/Users/aeid/!CIDRE/server/appData/delinq_imput.csv'

# lineAddress  = '/Users/aeid/!CIDRE/server/datax/gph_moracred.csv'

# gphAddress  = '/Users/aeid/!CIDRE/server/datax/gph_moracred.csv'

# fcstAddress = '/Users/aeid/!CIDRE/server/fcst/'

 

# Windows Parameters

mlmodel     = 'C:/Anton_d/out/full_balancedbaggingLog.pkl'

predmodel   = 'C:/Anton_d/out/predictor.pkl'

explData    = 'C:/Anton_d/out/X_test_mm.pkl'

yTestData   = 'C:/Anton_d/out/y_test_cl'

bdcTestData = 'C:/Anton_d/out/bdc_final'

idBDC       = 'C:/Anton_d/out/id_bdc'

bdcCollaterals = 'C:/Anton_d/out/bdcCollData.csv'

tagAddress  = 'C:/Anton_d/out/tags/tag_'

lgdAddress  = 'C:/Anton_d/Anton/appData/lgd.csv'

logAddress  = 'C:/Anton_d/Anton/pkl/logs/'

figAddress  = 'C:/Anton_d/out/figs/CC_'

delFile     = 'C:/Anton_d/Anton/appData/del_assignment_2.csv'

sysFeatFile = 'C:/Anton_d/Anton/appData/sysFeatures.csv'

delImpFile  = 'C:/Anton_d/Anton/appData/delinq_imput.csv'

gphAddress  = 'C:/Anton_d/Anton/datax/gph_moracred.csv'

lineAddress = 'C:/Anton_d/Anton/datax/gph_moracred.csv'

fcstAddress = 'C:/Anton_d/Anton/fcst/'

fcstAddress2 = 'C:/Anton_d/Anton/newFcst/'

###########################################################################################

 

pickle_in = open(mlmodel, 'rb')

classifier = pickle.load(pickle_in)

# Delinquency assignment

#@st.cache(allow_output_mutation=True)

def delAss(df):  

    # Asignamos comportamiento de pago

    delData = pd.read_csv(delFile)

    #delData

    appM = pd.merge(df, delData,  how='inner', on='idci')

    return appM

# Delinquency imputation

#@st.cache(allow_output_mutation=True)

def delImp(df):  

    # Asignamos comportamiento de pago

    delData = pd.read_csv(delImpFile)

    #delData

    appM = pd.merge(df, delData,  how='inner',

    on=['ag', 'Rango_Desembolso', 'destino'])

    return appM

# Asigna la LGD según tipo de Garantía

def lgdInput(df):

    lgdf = pd.DataFrame(columns=['Garantia'])

    lgdf.loc[0, 'Garantia'] = df.loc[0, 'c_coll']

    pdm = pd.read_csv(lgdAddress)

    df = pd.merge(lgdf, pdm, how='inner', on='Garantia')

    lgd0 = df.LGD[0]

    return lgd0

 

# Saco cosas para las graficas

def figures(df):  

    figCred = str(df.caedeccredito[0])

    figCli = str(df.caedeccliente[0])

    name = str(df.nombre[0])

    ci = str(df.idci[0])

    return figCred, figCli, name, ci

 

# Creo el registro//Acá crear base la datos

def logger(df):

    #caeCred = str(df.caedeccredito[0])

    #tag = tagAddress + caeCred + '.csv'

    #tagRisk = pd.read_csv(tag, header=0)

    #tagRisk.rename(columns = {'Caedec_5D':'caedeccredito'}, inplace = True)

    #df.caedeccredito = str(df.caedeccredito)

    #tagRisk.caedeccredito = str(tagRisk.caedeccredito)

    #pressLog = pd.merge(df, tagRisk, how="inner", on='caedeccredito')

 

   

    pressLog = df

    # pressLog['stamp'] = pd.datetime.now()

    # pressLog['stamp'] = pressLog['stamp'].apply(lambda x: pd.Timestamp(x).strftime('%B-%d-%Y %I:%M %p'))

    return pressLog

 

 

# tabla resumen

def summTable(df):

    stab1 = df[['nombre', 'idci', 'disb', 'intrate', 'tipomon', 'term']]

    stab1['disb'] = round(stab1.disb.astype(float), 0)

    stab1['intrate'] = round(stab1.intrate.astype(float), 1)

    stab1.intrate = stab1['intrate'].round(2)

    stab1 = stab1.rename(columns = {'nombre': 'Nombre', 'idci':'CI',

    'disb':'Monto solicitado (USD)', 'intrate': 'Tasa de interés (%)', 'tipomon':'Moneda',

    'term':'Plazo total (días)'})

    stab2 = df[['c_coll', 'destino', 'caedeccredito', 'caedeccliente', 'nrocodeudores',

    'sucursal', 'ag']]

    stab2 = stab2.rename(columns = {'c_coll': 'Garantía', 'destino':'Destino',

    'caedeccredito':'CAEDEC destino', 'caedeccliente': 'CAEDEC actividad',

    'nrocodeudores': 'Codeudores', 'sucursal':'Sucursal', 'ag':'Cód. Agencia'})

    stab3 = df[['ytot', 'yfix', 'yvar', 'etot', 'efix', 'evar', 'ass', 'equ', 'lia', 'profit', 'lev', 'gmar', 'efi']]

    # if df['tipomon'][0] == 'Bs.':

    #     stab3['ytot'] = round(stab3.ytot.astype(float)/6.86, 0)

    #     stab3['yfix'] = round(stab3.yfix.astype(float)/6.86, 0)

    #     stab3['yvar'] = round(stab3.yvar.astype(float)/6.86, 0)

    #     stab3['etot'] = round(stab3.etot.astype(float)/6.86, 0)

    #     stab3['efix'] = round(stab3.efix.astype(float)/6.86, 0)

    #     stab3['evar'] = round(stab3.evar.astype(float)/6.86, 0)

    #     stab3['ass'] = round(stab3.ass.astype(float)/6.86, 0)

    #     stab3['equ'] = round(stab3.equ.astype(float)/6.86, 0)

    #     stab3['lia'] = round(stab3.lia.astype(float)/6.86, 0)

    #     stab3['profit'] = round(stab3.profit.astype(float)/6.86, 0)

 

    # else:

    #     stab3['ytot'] = round(stab3.ytot.astype(float), 0)

    #     stab3['yfix'] = round(stab3.yfix.astype(float), 0)

    #     stab3['yvar'] = round(stab3.yvar.astype(float), 0)

    #     stab3['etot'] = round(stab3.etot.astype(float), 0)

    #     stab3['efix'] = round(stab3.efix.astype(float), 0)

    #     stab3['evar'] = round(stab3.evar.astype(float), 0)

    #     stab3['ass'] = round(stab3.ass.astype(float), 0)

    #     stab3['equ'] = round(stab3.equ.astype(float), 0)

    #     stab3['lia'] = round(stab3.lia.astype(float), 0)

    #     stab3['profit'] = round(stab3.profit.astype(float), 0)

    stab3['lev'] = round(stab3.lev.astype(float), 1)

    stab3['gmar'] = round(stab3.gmar.astype(float), 1)

    stab3['efi'] = round(stab3.efi.astype(float), 1)

    stab3 = stab3.rename(columns = {'ytot': 'Ingreso total (USD)', 'yfix':'Ingreso fijo (USD)',

    'yvar':'Ingreso variable (USD)', 'etot': 'Gasto total (USD)', 'efix': 'Gasto fijo (USD)',

    'evar':'Gasto variable (USD)', 'ass':'Activo (USD)', 'equ':'Patrimonio (USD)', 'lia':'Pasivo (USD)',

    'profit':'Utilidad (USD)', 'lev':'Apalancamiento (%)', 'gmar':'Margen bruto (%)', 'efi':'Eficiencia de activos (%)'})

    return stab1, stab2, stab3

###########################################################################################

# Esta es la parte de html

def main():  

     

    # front end elements of the web page

    html_temp = """

    <div style ="background-color:OliveDrab;padding:13px">

    <h1 style ="color:black;text-align:center;">Perfil de Riesgo Crediticio por Aprendizaje Automático</h1>

    </div>

    """

    st.set_page_config(layout="wide")

    #st.beta_set_page_config(page_title='your_title', page_icon = favicon, layout = 'wide', initial_sidebar_state = 'auto')

    # display the front end aspect

    st.markdown(html_temp, unsafe_allow_html = True)

     

    # following lines create boxes in which user can enter data required to make prediction

    #fileEval = file_selector()

   

 

    #@st.cache(allow_output_mutation=True)

    #def get_data():

    #    fileEval

    #    return fileEval

 

    #fileEval = get_data()

 

    st.markdown(

    '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@4.5.3/dist/css/bootstrap.min.css" integrity="sha384-TX8t27EcRE3e/ihU7zmQxVncDAy5uIKz4rEkgIXeMed4M0jlfIDPvg6uqKI2xXr2" crossorigin="anonymous">',

    unsafe_allow_html=True,

    )

    query_params = st.experimental_get_query_params()

    tabs = ["Archivo", "Datos", "Explainer", "Shap", "RaR", "Predicciones"]

    if "tab" in query_params:

        active_tab = query_params["tab"][0]

    else:

        active_tab = "Archivo"

 

    if active_tab not in tabs:

        st.experimental_set_query_params(tab="Archivo")

        active_tab = "Archivo"

 

    li_items = "".join(

        f"""

        <li class="nav-item">

            <a class="nav-link{' active' if t==active_tab else ''}" href="/?tab={t}">{t}</a>

        </li>

        """

        for t in tabs

    )

    tabs_html = f"""

        <ul class="nav nav-tabs">

        {li_items}

        </ul>

    """

 

    st.markdown(tabs_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    Temp = 'C:/Anton_d/tempDir/temp.xlsm'

 

    if active_tab == "Archivo":

        fileEval = st.file_uploader("Cargue un archivo", type=['xlsm'])

 

        def uploaded_file(uploadedfile):

            with open(os.path.join('C:/Anton_d/tempDir','temp.xlsm'), 'wb') as f:

                f.write(uploadedfile.getbuffer())

            return st.success('File saved')

        if fileEval:

            uploaded_file(fileEval)

 

   

    if active_tab == "Datos":

        # fileEval = st.file_uploader("Cargue un archivo", type=['xlsm'])

 

        # def uploaded_file(uploadedfile):

        #     with open(os.path.join('C:/Anton_d/tempDir','temp.xlsm'), 'wb') as f:

        #         f.write(uploadedfile.getbuffer())

        #     return st.success('File saved')

        # if fileEval:

        #     uploaded_file(fileEval)

 

        #Temp_process = st.button('Procesar')        

        # when 'Predict' is clicked, make the prediction and store it

        #if st.button("Procesar"):

        #if uploaded:

 

        dataRaw = fileInput(Temp)

        data    = delAss(dataRaw)

        dataI   = delImp(dataRaw)

        dataI['idpers'] = 'Cliente nuevo'

        if len(data) == 1:

            st.success('El cliente tiene datos válidos de historial de pago')

            result   = prediction(data, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

            result2  = predictor(data, predmodel)

            expYint  = amortization_table(data)

            lgd      = lgdInput(data)

            sumTab   = summTable(data)

            stt1, stt2, stt3 = summTable(data)

            figs     = figures(data)

            log      = logger(data)

            strAg    = data.ag[0]

            logName  = 'log_' + data.idci[0]

        else:

            st.error('El cliente es nuevo o no tiene un historial de pago válido')

            st.error('Se realizó una imputación del comportamiento de pago')

            result   = prediction(dataI, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

            result2  = predictor(dataI, predmodel)

            expYint  = amortization_table(dataI)

            lgd      = lgdInput(dataI)

            sumTab   = summTable(dataI)

            stt1, stt2, stt3 = summTable(dataI)

            figs     = figures(dataI)

            log      = logger(dataI)

            strAg    = dataI.ag[0]

            logName  = 'log_' + dataI.idci[0]

 

        pdef     = result[1]

        expl     = result[2]

        pdef     = pdef*100

        lgd      = lgd*100

        ead      = expYint[2]

        expLoss  = (expYint[2]*-1)*(lgd/100)*(pdef/100)

        costFin  = expYint[2]*0.0255*-1

        yint     = expYint[0]*-1

        raroc    = (((expYint[0]*-1) - expLoss)/(ead*-1)*100)-2.55

        fcred    = figs[0]

        fcli     = figs[1]

        gphCred  = grapher(fcred, lineAddress)

        gphCli   = grapher(fcli, lineAddress)

        barCredSF  = barer(fcred, 'Sistema financiero', gphAddress)

        barCredCI  = barer(fcred, 'CIDRE IFD', gphAddress)

        barCredAG  = barer(fcred, strAg, gphAddress)

        barCliSF  = barer(fcli, 'Sistema financiero', gphAddress)

        barCliCI  = barer(fcli, 'CIDRE IFD', gphAddress)

        barCliAG  = barer(fcli, strAg, gphAddress)

        fcstCredSF  = fliner2(fcred, 'SF', fcstAddress2)

        fcstCredICI = fliner(fcred, 'ICI', fcstAddress)

       

        log['pred_pd'] = pdef

        log['pred_decision'] = result[0]

        log['raroc'] = raroc

        log['lgd'] = lgd

        log['expLoss'] = expLoss

        log.to_csv(logAddress + logName + '.csv', mode = 'a')

       

        st.markdown("""<hr style="height:2px;border:none;color:#333;background-color:#333;">""", unsafe_allow_html=True)

       

        col1, mid, col2 = st.columns([5,1,5])

 

        with col1:

            st.subheader('Datos del cliente')

            st.write(f'**Nombre**: {stt1.iloc[0, 0]}')

            st.markdown("""---""")

            st.write(f'**CI**: {stt1.iloc[0, 1]}')

            st.markdown("""---""")

            st.write(f'**Sucursal**: {stt2.iloc[0, 5]}')

            st.markdown("""---""")

            st.write(f'**Cód. Agencia**: {stt2.iloc[0, 6]}')

            st.markdown("""---""")

            st.write(f'**Codeudores**: {stt2.iloc[0, 4]}')

            st.markdown("""---""")

 

        with col2:

            st.subheader('Datos de la operación')

            st.write(f'**Monto solicitado (USD)**:' '${:,.0f}'.format(stt1.iloc[0, 2]))

            st.markdown("""---""")

            st.write(f'**Tasa de interés**: {stt1.iloc[0, 3]:.2%}')

            st.markdown("""---""")

            st.write(f'**Moneda**: {stt1.iloc[0, 4]}')

            st.markdown("""---""")

            st.write(f'**Plazo total (días)**: {stt1.iloc[0, 5]:,.0f}')  

            st.markdown("""---""")        

            st.write(f'**Garantía**: {stt2.iloc[0, 0]}')

            st.markdown("""---""")

            st.write(f'**Destino**: {stt2.iloc[0, 1]}')

            st.markdown("""---""")

            st.write(f'**CAEDEC destino**: {stt2.iloc[0, 2]}')

            st.markdown("""---""")

            st.write(f'**CAEDEC actividad**: {stt2.iloc[0, 3]}')

 

        st.markdown("""<hr style="height:2px;border:none;color:#333;background-color:#333;">""", unsafe_allow_html=True)

 

        st.subheader('Datos de la declaración jurada')

        col1, mid, col2 = st.columns([5,1,5])          

        with col1:

            st.write(f'**Ingreso total**:' '${:,.0f}'.format(stt3.iloc[0, 0]))

            st.markdown("""---""")

            st.write(f'**Ingreso fijo**:' '${:,.0f}'.format(stt3.iloc[0, 1]/6.86))

            st.markdown("""---""")

            st.write(f'**Ingreso variable**:' '${:,.0f}'.format(stt3.iloc[0, 2]/6.86))

            st.markdown("""---""")

            st.write(f'**Gasto total**:' '${:,.0f}'.format(stt3.iloc[0, 3]))

            st.markdown("""---""")

            st.write(f'**Gasto fijo**:' '${:,.0f}'.format(stt3.iloc[0, 4]/6.86))

            st.markdown("""---""")

            st.write(f'**Gasto variable**:' '${:,.0f}'.format(stt3.iloc[0, 5]/6.86))

            st.markdown("""---""")

 

        with col2:    

            st.write(f'**Activo**:' '${:,.0f}'.format(stt3.iloc[0, 6]))

            st.markdown("""---""")

            st.write(f'**Patrimonio**:' '${:,.0f}'.format(stt3.iloc[0, 7]))

            st.markdown("""---""")

            st.write(f'**Pasivo**:' '${:,.0f}'.format(stt3.iloc[0, 8]))

            st.markdown("""---""")

            st.write(f'**Utilidad**:' '${:,.0f}'.format(stt3.iloc[0, 9]))    

            st.markdown("""---""")          

            st.write(f'**Apalancamiento**: {stt3.iloc[0, 10]:.2%}')

            st.markdown("""---""")

            st.write(f'**Margen bruto**: {stt3.iloc[0, 11]:.2%}')

            st.markdown("""---""")

            st.write(f'**Eficiencia de activos**: {stt3.iloc[0, 12]:.2%}')  

 

        st.markdown("""<hr style="height:2px;border:none;color:#333;background-color:#333;">""", unsafe_allow_html=True)

        #st.write('Cliente:', figs[2], 'CI:', figs[3])

        st.subheader('Probabilidad de incumplimiento')

 

        if result[0] == 'BAJO riesgo':

            st.success(f'La probabilidad de incumplimiento es **{pdef:.1f}%** y no supera el umbral de riesgo establecido del **{result[3]*100:.1f}%**')

        else:

            st.error(f'La probabilidad de incumplimiento es **{pdef:.1f}%** y supera el umbral de riesgo establecido del **{result[3]*100:.1f}%**.')

   

        md_pdNote = fr"""<small> Existe un **{pdef:.1f}%** de probabilidad de que el cliente incurra en un episodio de más de 30 días de incumplimiento en esta operación. </small> """

        st.markdown(md_pdNote, unsafe_allow_html = True)

 

        st.markdown("""<hr style="height:2px;border:none;color:#333;background-color:#333;">""", unsafe_allow_html=True)

        ypred = result2[2]

        if stt1.iloc[0, 4] == 'Bs.':

            ypred = ypred/6.86

        ydec  = result2[3]

        err = ((ydec-ypred)/ypred)*100

 

        st.subheader('Detección de anomalías en la declaración')

        # if err == 'Ingreso declarado anómalo':

        #     st.error(f'Ingreso declarado anómalo')

        # else:

        #     st.success(f'Ingreso declarado normal')

 

        if err > 10:

            st.error(f'Ingreso declarado anómalo')

        elif err < -10:

            st.success(f'Ingreso declarado anómalo')

        else:

            st.success(f'Ingreso declarado normal')

       

        st.write(f'**Ingreso pronosticado**: ${ypred:,.0f}')

        st.write(f'**Ingreso declarado**: ${ydec:,.0f}')

        st.write(f'**Variación**: {err:.2f}%')

 

        md_pdNote2 = fr"""<small> El ingreso declarado es considerado anómalo cuando varía en más del **10%** en relación al ingreso pronosticado. Cuando la variación tiene signo positivo, el cliente ha declarado un ingreso mayor al esperado. Cuando la variación tiene signo negativo, el cliente ha declarado un ingreso menor al esperado. </small> """

        st.markdown(md_pdNote2, unsafe_allow_html = True)

 

        #col1, mid, col2 = st.columns([20,1,20])

        #with col1:

        #    st.plotly_chart(result[3])

        # with col2:

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(' ')

        #     st.write(fr'La $pd$ de esta operación está marcada con la línea roja.')

        #     st.write('La zona verde denota operaciones del menor riesgo de incumplimiento posible')

        #     st.write(fr'La zona amarilla denota operaciones con $pd$ inferior al umbral de riesgo, pero superior a la $pd$ promedio de las operaciones menos riesgosas')

        #     st.write(fr'La zona roja denota operaciones con $pd$ superior al umbral de riesgo')

        #     st.write(fr'La zona negra denota operaciones con $pd$ superior al umbral de riesgo, y además superior a la $pd$ promedio de las operaciones más riesgosas')

 

        #with open(os.path.join('C:/Anton_d/Anton/pkl/logs', str(stt1.iloc[0, 1]) + "_" + str(date.today()) + ".xlsm"), 'wb') as f:

        #    f.write(st.session_state[fileEval].getbuffer())

 

        copyfile(Temp, 'C:/Anton_d/Anton/pkl/logs/' + str(stt1.iloc[0, 1]) + "_" + str(date.today()) + ".xlsm")

 

 

    elif active_tab == "Explainer":

 

            dataRaw = fileInput(Temp)

            data    = delAss(dataRaw)

            dataI   = delImp(dataRaw)

            dataI['idpers'] = 'Cliente nuevo'

            if len(data) == 1:

                st.success('El cliente tiene datos válidos de historial de pago')

                result   = prediction(data, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(data)

                lgd      = lgdInput(data)

                sumTab   = summTable(data)

                figs     = figures(data)

                log      = logger(data)

                strAg    = data.ag[0]

                logName  = 'log_' + data.idci[0]

            else:

                st.error('El cliente es nuevo o no tiene un historial de pago válido')

                st.error('Se realizó una imputación del comportamiento de pago')

                result   = prediction(dataI, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(dataI)

                lgd      = lgdInput(dataI)

                sumTab   = summTable(dataI)

                figs     = figures(dataI)

                log      = logger(dataI)

                strAg    = dataI.ag[0]

                logName  = 'log_' + dataI.idci[0]

   

            pdef     = result[1]

            expl     = result[2]

            pdef     = pdef*100

            lgd      = lgd*100

            ead      = expYint[2]

            expLoss  = (expYint[2]*-1)*(lgd/100)*(pdef/100)

            costFin  = expYint[2]*0.0255*-1

            yint     = expYint[0]*-1

            raroc    = (((expYint[0]*-1) - expLoss)/(ead*-1)*100)-2.55

            fcred    = figs[0]

            fcli     = figs[1]

            gphCred  = grapher(fcred, lineAddress)

            gphCli   = grapher(fcli, lineAddress)

            barCredSF  = barer(fcred, 'Sistema financiero', gphAddress)

            barCredCI  = barer(fcred, 'CIDRE IFD', gphAddress)

            barCredAG  = barer(fcred, strAg, gphAddress)

            barCliSF  = barer(fcli, 'Sistema financiero', gphAddress)

            barCliCI  = barer(fcli, 'CIDRE IFD', gphAddress)

            barCliAG  = barer(fcli, strAg, gphAddress)

            fcstCredSF  = fliner2(fcred, 'SF', fcstAddress2)

            fcstCredICI = fliner(fcred, 'ICI', fcstAddress)

           

            log['pred_pd'] = pdef

            log['pred_decision'] = result[0]

            log['raroc'] = raroc

            log['lgd'] = lgd

            log['expLoss'] = expLoss

            log.to_csv(logAddress + logName + '.csv', mode = 'a')

            md_pd = fr"""La probabilidad de incumplimiento, $pd$, de la operación es **{pdef:.1f}%** y está afectada por los siguientes factores: """

            st.markdown(md_pd)

            #components.html(expl.as_html(), height=400)

            #fig123=expl.save_to_file('lime.html')

            #fig123=expl.as_pyplot_figure()

            #fig123

            #fig256=pd.DataFrame(expl.as_list())

            #fig256

 

            # Data_RE = data.rename(columns = {'graciaendias':'Gracia',

            # 'intrate':'Tasa',

            # 'valorafavordelaentidadus':'Valor_A_Favor',

            # 'Rango_Desembolso':'Rango_Desembolso',

            # 'disb':'Desembolso', 'colvalue':'Valor_Garantia',

            # 'recvalue':'Valor_Recuperacion', 'hipvalue':'Valor_Hipoteca',

            # 'colCoverage':'Cobertura_Garantia', 'term':'Plazo',

            # 'inst':'Nro_Cuotas', 'ass':'Activo', 'lia':'Pasivo', 'equ':'Patrimonio',

            # 'yfix':'Ingreso_Fijo', 'yvar':'Ingreso_Variable', 'efix':'Gasto_Fijo', 'evar':'Gasto_Variable',

            # 'profit':'Utilidad', 'pctyfix':'pct_Ingreso_Fijo', 'pctyvar':'pct_Ingreso_Variable',

            # 'pctefix':'pct_Gasto_Fijo', 'pctevar':'pct_Gasto_Variable', 'fixedrate':'Tasa_Fija',

            # 'lenk':'Periodo_Capital', 'leni':'Periodo_Intereses', 'd_reprog':'Reprog_Anteriores',

            # 'reprog_s_des':'pct_Monto_Reprog', 'timetorep':'Dias_Hasta_Reprog', 'roa':'ROA',

            # 'roe':'ROE', 'lev':'Apalancamiento', 'efi':'Eficiencia', 'gmar':'Margen_Utilidad',

            # 'totAcumDel':'Dias_Mora_Acum', 'avgSddel':'DesvEst_Dias_Mora',

            # 'pct_maxdel_obsTime':'pct_MoraAcum_TotalPlazo', 'pct_maxdel_acumdel':'pct_MoraMaxima_MoraTotal',

            # 'ytot':'Ingreso_Total', 'etot':'Gasto_Total', 'grace':'Gracia',

            # 'sucursal_PLZ CBBA':'Sucursal_Cbba', 'sucursal_PLZ CHUQSACA':'Sucursal_CHQ',

            # 'sucursal_PLZ PANDO':'Sucursal_PAN', 'sucursal_PLZ POTOSI':'sucursal_POT',

            # 'sucursal_PLZ STA CRUZ':'Sucursal_SCZ', 'sucursal_PLZ TARIJA':'Sucursal_TJA',

            # 'ag_a_101':'Ag_Sucre', 'ag_a_303':'Ag_Muyurina', 'ag_a_306':'Ag_Tiraque', 'ag_a_307':'Ag_Mizque',

            # 'ag_a_308':'Ag_Chimore', 'ag_a_309':'Ag_Entre_Rios', 'ag_a_501':'Ag_Potosi', 'ag_a_601':'Ag_Tarija',

            # 'ag_a_703':'Ag_Plan_3000', 'ag_a_704':'Ag_Montero', 'ag_a_705':'Ag_Vallegrande', 'ag_a_706':'Ag_San_Julian',

            # 'ag_a_902':'Ag_Cobija', 'c_coll_1. Hip. Vivienda':'gar_Hipotecaria_Viv',

            # 'c_coll_2. Otras hipotecas':'gar_Otras_Hipotecas', 'c_coll_3. Prend. Maquin.':'gar_Prend_Maquinaria',

            # 'c_coll_6. Quirografaria:, otras prendas':'gar_Quirografaria_Otras', 'c_objcred_OC1':'Objeto_OC1',

            # 'c_objcred_OH4':'Objeto_OH4', 'c_objcred_ON3':'Objeto_ON3', 'c_educ_2 PRIMARIA':'Primaria_Completa',

            # 'c_educ_3 BACHILLER':'Secundaria_Completa', 'c_educ_5 LICENCIATURA/POSTGRADO':'Educ_Superior',

            # 'c_catcred_H1':'Categoria_H1', 'c_catcred_M0':'Categoria_M0', 'c_catcred_M2':'Categoria_M2',

            # 'c_catcred_M7':'Categoria_M7', 'c_catcred_N0':'Categoria_N0', 'c_catcred_P3':'Categoria_P3',

            # 'Destino_2. Productivo':'Destino_Productivo', 'Destino_3. Vivienda':'Destino_Vivienda',

            # 'Destino_5. Servicios':'Destino_Servicios', 'Destino_6. Consumo':'Destino_Consumo'})

           

 

 

            # X_test_re = pd.read_pickle(explData)

            # y_test  = pd.read_pickle(yTestData)

            # X_bdc = pd.read_pickle(bdcTestData)

            # X_bdc = X_bdc[X_test_re.columns.tolist()]

            # pd_pred  = classifier.predict_proba(X_test_re)

            # bdc_pred = classifier.predict_proba(X_bdc)

            # pd_preds   = pd.DataFrame(pd_pred[:,1], columns = ['prob_delinq'])

            # bdc_preds  = pd.DataFrame(bdc_pred[:,1], columns = ['prob_delinq'])

            # precision_x, recall_x, thresholds_x = precision_recall_curve(y_test, pd_preds['prob_delinq'])

            # fscore_x  = (2 * precision_x * recall_x) / (precision_x + recall_x)

            # ix_x = argmax(fscore_x)

           

           

            pp_1={'PDEF':[pdef]}

            pp=pd.DataFrame(pp_1)

            pp['Bajo riesgo']= 100 - pp['PDEF']

            pp['Alto riesgo']= pp['PDEF']

            pp = pp.melt(id_vars =['PDEF'])

            #pp_bar= pp.plot(kind='barh', stacked=True, x='variable', y= 'value', color=(pp['variable'] == 'Bajo riesgo').map({True: 'g', False: 'red'}), legend=False, title='Prediction probabilities', pattern_shape=(pp['variable'] == 'Bajo riesgo'), pattern_shape_sequence=[".", "x"])

            #pp_bar.set_ylabel("", labelpad=20, weight='bold', size=12)

            #pp_bar

            pp_bar = px.bar(pp, x='value', y= 'variable', orientation='h', color='variable', color_discrete_map={"Bajo riesgo": "green", "Alto riesgo": "red"}, pattern_shape="variable", pattern_shape_map={"Bajo riesgo": ".", "Alto riesgo": "/"}, title='Prediction probabilities', hover_data=['variable', 'value'])  

            pp_bar.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)',}, showlegend=False, margin=dict(l=150, r=150, t=150, b=150))

            st.plotly_chart(pp_bar)

 

            col1,col2 = st.columns([20,10])

            with col1:  

                st.subheader('Contribución a la cuantificación del riesgo')            

                hola= pd.DataFrame(expl.as_list(label=1), columns=['Feature', 'Value'])

                hola.sort_values(by=['Value'], ascending=True, inplace=True)

                #chau = hola.plot(kind='barh', x='Feature', y='Value', color=(hola['Value'] > 0).map({True: 'red', False: 'g'}), legend=False, title='Bajo riesgo      Alto riesgo')

                #chau.set_ylabel("Factor", labelpad=20, weight='bold', size=12)

                hola['Color'] = np.where(hola['Value']>0, 'red', 'green')

                chau = px.bar(hola, x='Value', y= 'Feature', orientation='h',color='Color', color_discrete_map={"red": "red", "green": "green"}, pattern_shape="Color", pattern_shape_map={"red": ".", "green": "/"}, hover_data={'Color':False})

                chau.update_layout({'plot_bgcolor': 'rgba(0, 0, 0, 0)', 'paper_bgcolor': 'rgba(0, 0, 0, 0)',}, showlegend=False, title={'text': "Bajo riesgo      Alto riesgo", 'y':0.9, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'})

                chau

            with col2:

                st.subheader('Características del cliente')

                hola = hola.drop(['Color'], axis=1)

                hola['Feature'] = hola['Feature'].str.replace('\d+', '')

                hola['Feature'] = hola['Feature'].str.replace('Categoria_P', 'Categoria_P3')

                hola['Feature'] = hola['Feature'].str.replace('Categoria_M', 'Categoria_M2')

                hola['Feature'] = hola['Feature'].str.replace('Categoria_H', 'Categoria_H1')

                hola['Feature'] = hola['Feature'].str.replace('Categoria_N', 'Categoria_N0')

                hola['Feature'] = hola['Feature'].str.replace('.','')

                hola['Feature'] = hola['Feature'].str.replace('<=','')

                hola['Feature'] = hola['Feature'].str.replace('>','')

                hola['Feature'] = hola['Feature'].str.replace('<','')

                hola['Feature'] = hola['Feature'].str.replace('=>','')

                hola['Feature'] = hola['Feature'].str.replace('\s+','')

                hola['Feature'] = hola['Feature'].str.replace('-','')

                hola= hola.set_index('Feature').T

                list1=hola.columns.intersection(result[4].columns)

                DT = result[4][list1]

                DT = DT.melt()

                #DT = pd.DataFrame(DT)

                #st.dataframe(DT)

                DT=st.table(DT.style.format({'value': "{:.2f}"}))

                #st.dataframe(DT.style.format({'value': "{:.2f}"}))

                #st.dataframe(DT.style.set_properties(subset=['variable', 'value'], **{'width': '500px'}))

 

    elif active_tab == "Shap":

        #if Temp_process:

           

            # dataRaw = fileInput(Temp)

            # data    = delAss(dataRaw)

            # dataI   = delImp(dataRaw)

            # dataI['idpers'] = 'Cliente nuevo'

            # if len(data) == 1:

            #     st.success('El cliente tiene datos válidos de historial de pago')

            #     result   = prediction(data, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

            #     expYint  = amortization_table(data)

            #     lgd      = lgdInput(data)

            #     sumTab   = summTable(data)

            #     figs     = figures(data)

            #     log      = logger(data)

            #     strAg    = data.ag[0]

            #     logName  = 'log_' + data.idci[0]

            # else:

            #     st.error('El cliente es nuevo o no tiene un historial de pago válido')

            #     st.error('Se realizó una imputación del comportamiento de pago')

            #     result   = prediction(dataI, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

            #     expYint  = amortization_table(dataI)

            #     lgd      = lgdInput(dataI)

            #     sumTab   = summTable(dataI)

            #     figs     = figures(dataI)

            #     log      = logger(dataI)

            #     strAg    = dataI.ag[0]

            #     logName  = 'log_' + dataI.idci[0]

   

            # pdef     = result[1]

            # expl     = result[2]

            # pdef     = pdef*100

            # lgd      = lgd*100

            # ead      = expYint[2]

            # expLoss  = (expYint[2]*-1)*(lgd/100)*(pdef/100)

            # costFin  = expYint[2]*0.0255*-1

            # yint     = expYint[0]*-1

            # raroc    = (((expYint[0]*-1) - expLoss)/(ead*-1)*100)-2.55

            # fcred    = figs[0]

            # fcli     = figs[1]

            # gphCred  = grapher(fcred, lineAddress)

            # gphCli   = grapher(fcli, lineAddress)

            # barCredSF  = barer(fcred, 'Sistema financiero', gphAddress)

            # barCredCI  = barer(fcred, 'CIDRE IFD', gphAddress)

            # barCredAG  = barer(fcred, strAg, gphAddress)

            # barCliSF  = barer(fcli, 'Sistema financiero', gphAddress)

            # barCliCI  = barer(fcli, 'CIDRE IFD', gphAddress)

            # barCliAG  = barer(fcli, strAg, gphAddress)

            # fcstCredSF  = fliner2(fcred, 'SF', fcstAddress2)

            # fcstCredICI = fliner(fcred, 'ICI', fcstAddress)

           

            # log['pred_pd'] = pdef

            # log['pred_decision'] = result[0]

            # log['raroc'] = raroc

            # log['lgd'] = lgd

            # log['expLoss'] = expLoss

            # log.to_csv(logAddress + logName + '.csv', mode = 'a')

 

            # Data_RE = data.rename(columns = {'graciaendias':'Gracia',

            # 'intrate':'Tasa',

            # 'valorafavordelaentidadus':'Valor_A_Favor',

            # 'Rango_Desembolso':'Rango_Desembolso',

            # 'disb':'Desembolso', 'colvalue':'Valor_Garantia',

            # 'recvalue':'Valor_Recuperacion', 'hipvalue':'Valor_Hipoteca',

            # 'colCoverage':'Cobertura_Garantia', 'term':'Plazo',

            # 'inst':'Nro_Cuotas', 'ass':'Activo', 'lia':'Pasivo', 'equ':'Patrimonio',

            # 'yfix':'Ingreso_Fijo', 'yvar':'Ingreso_Variable', 'efix':'Gasto_Fijo', 'evar':'Gasto_Variable',

            # 'profit':'Utilidad', 'pctyfix':'pct_Ingreso_Fijo', 'pctyvar':'pct_Ingreso_Variable',

            # 'pctefix':'pct_Gasto_Fijo', 'pctevar':'pct_Gasto_Variable', 'fixedrate':'Tasa_Fija',

            # 'lenk':'Periodo_Capital', 'leni':'Periodo_Intereses', 'd_reprog':'Reprog_Anteriores',

            # 'reprog_s_des':'pct_Monto_Reprog', 'timetorep':'Dias_Hasta_Reprog', 'roa':'ROA',

            # 'roe':'ROE', 'lev':'Apalancamiento', 'efi':'Eficiencia', 'gmar':'Margen_Utilidad',

            # 'totAcumDel':'Dias_Mora_Acum', 'avgSddel':'DesvEst_Dias_Mora',

            # 'pct_maxdel_obsTime':'pct_MoraAcum_TotalPlazo', 'pct_maxdel_acumdel':'pct_MoraMaxima_MoraTotal',

            # 'ytot':'Ingreso_Total', 'etot':'Gasto_Total', 'grace':'Gracia',

            # 'sucursal_PLZ CBBA':'Sucursal_Cbba', 'sucursal_PLZ CHUQSACA':'Sucursal_CHQ',

            # 'sucursal_PLZ PANDO':'Sucursal_PAN', 'sucursal_PLZ POTOSI':'sucursal_POT',

            # 'sucursal_PLZ STA CRUZ':'Sucursal_SCZ', 'sucursal_PLZ TARIJA':'Sucursal_TJA',

            # 'ag_a_101':'Ag_Sucre', 'ag_a_303':'Ag_Muyurina', 'ag_a_306':'Ag_Tiraque', 'ag_a_307':'Ag_Mizque',

            # 'ag_a_308':'Ag_Chimore', 'ag_a_309':'Ag_Entre_Rios', 'ag_a_501':'Ag_Potosi', 'ag_a_601':'Ag_Tarija',

            # 'ag_a_703':'Ag_Plan_3000', 'ag_a_704':'Ag_Montero', 'ag_a_705':'Ag_Vallegrande', 'ag_a_706':'Ag_San_Julian',

            # 'ag_a_902':'Ag_Cobija', 'c_coll_1. Hip. Vivienda':'gar_Hipotecaria_Viv',

            # 'c_coll_2. Otras hipotecas':'gar_Otras_Hipotecas', 'c_coll_3. Prend. Maquin.':'gar_Prend_Maquinaria',

            # 'c_coll_6. Quirografaria:, otras prendas':'gar_Quirografaria_Otras', 'c_objcred_OC1':'Objeto_OC1',

            # 'c_objcred_OH4':'Objeto_OH4', 'c_objcred_ON3':'Objeto_ON3', 'c_educ_2 PRIMARIA':'Primaria_Completa',

            # 'c_educ_3 BACHILLER':'Secundaria_Completa', 'c_educ_5 LICENCIATURA/POSTGRADO':'Educ_Superior',

            # 'c_catcred_H1':'Categoria_H1', 'c_catcred_M0':'Categoria_M0', 'c_catcred_M2':'Categoria_M2',

            # 'c_catcred_M7':'Categoria_M7', 'c_catcred_N0':'Categoria_N0', 'c_catcred_P3':'Categoria_P3',

            # 'Destino_2. Productivo':'Destino_Productivo', 'Destino_3. Vivienda':'Destino_Vivienda',

            # 'Destino_5. Servicios':'Destino_Servicios', 'Destino_6. Consumo':'Destino_Consumo'})

 

            # classifier=pickle.load(open(mlmodel, 'rb'))

            # X_test_re = pd.read_pickle(explData)

            # y_test  = pd.read_pickle(yTestData)

            # X_bdc = pd.read_pickle(bdcTestData)

            # X_bdc = X_bdc[X_test_re.columns.tolist()]

            # pd_pred  = classifier.predict_proba(X_test_re)

            # #bdc_pred = classifier.predict_proba(X_bdc)

            # pd_preds   = pd.DataFrame(pd_pred[:,1], columns = ['prob_delinq'])

            # bdc_preds  = pd.DataFrame(bdc_pred[:,1], columns = ['prob_delinq'])

            # precision_x, recall_x, thresholds_x = precision_recall_curve(y_test, pd_preds['prob_delinq'])

            # fscore_x  = (2 * precision_x * recall_x) / (precision_x + recall_x)

            # ix_x = argmax(fscore_x)

 

            # X_train_mm = pd.read_pickle('C:/Anton_d/out/X_train_mm.pkl')

            # y_train_cl = pd.read_pickle('C:/Anton_d/out/y_train_cl.pkl')

            # background = shap.maskers.Independent(X_train_mm, max_samples=100)

            # explainer = shap.Explainer(classifier, background)

            # shap_values = explainer(X_train_mm[:1000])

 

            # #f123=shap.plots.scatter(shap_values[:,"ROE"])

            # shap.plots.bar(shap_values)

           

            col1, mid, col2 = st.columns([1,1,20])

            #st.image('C:/Anton_d/shap.png', use_column_width=True)

            with col2:

                st.subheader('Relación entre caracteristicas del cliente y probabilidad de incumplimiento')

                image1 = Image.open('C:/Anton_d/shap.png')

                st.image(image1, width=None)

 

            # def st_shap(plot, height=None):

            #     shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"

            #     components.html(shap_html, height=height)

 

 

           

            #f456

            #classifier = sklearn.classifier.SVC(kernel='rbf', probability=True)

            #classifier.fit(X_train_mm, y_train_cl)

            #predict = model.predict(X_test_re)

            #explainer = shap.KernelExplainer(svm.predict_proba, X_train, link="logit")

            #shap_values = explainer.shap_values(X_test, nsamples=100)

            #explainer = shap.KernelExplainer(classifier.predict_proba, X_test_re)

            #shap_values = explainer.shap_values(X_test_re, nsamples=100)

            #fig1234=shap.force_plot(explainer.expected_value[0], shap_values[0][0,:], X_test_re.iloc[0,:], link="logit")

           

            #fig1234

           

 

    elif active_tab == "RaR":

        #if Temp_process:

           

            dataRaw = fileInput(Temp)

            data    = delAss(dataRaw)

            dataI   = delImp(dataRaw)

            dataI['idpers'] = 'Cliente nuevo'

            if len(data) == 1:

                st.success('El cliente tiene datos válidos de historial de pago')

                result   = prediction(data, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(data)

                lgd      = lgdInput(data)

                sumTab   = summTable(data)

                figs     = figures(data)

                log      = logger(data)

                strAg    = data.ag[0]

                logName  = 'log_' + data.idci[0]

            else:

                st.error('El cliente es nuevo o no tiene un historial de pago válido')

                st.error('Se realizó una imputación del comportamiento de pago')

                result   = prediction(dataI, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(dataI)

                lgd      = lgdInput(dataI)

                sumTab   = summTable(dataI)

                figs     = figures(dataI)

                log      = logger(dataI)

                strAg    = dataI.ag[0]

                logName  = 'log_' + dataI.idci[0]

   

            pdef     = result[1]

            expl     = result[2]

            pdef     = pdef*100

            lgd      = lgd*100

            ead      = expYint[2]

            expLoss  = (expYint[2]*-1)*(lgd/100)*(pdef/100)

            costFin  = expYint[2]*0.0255*-1

            yint     = expYint[0]*-1

            raroc    = (((expYint[0]*-1) - expLoss)/(ead*-1)*100)-2.55

            fcred    = figs[0]

            fcli     = figs[1]

            gphCred  = grapher(fcred, lineAddress)

            gphCli   = grapher(fcli, lineAddress)

            barCredSF  = barer(fcred, 'Sistema financiero', gphAddress)

            barCredCI  = barer(fcred, 'CIDRE IFD', gphAddress)

            barCredAG  = barer(fcred, strAg, gphAddress)

            barCliSF  = barer(fcli, 'Sistema financiero', gphAddress)

            barCliCI  = barer(fcli, 'CIDRE IFD', gphAddress)

            barCliAG  = barer(fcli, strAg, gphAddress)

            fcstCredSF  = fliner2(fcred, 'SF', fcstAddress2)

            fcstCredICI = fliner(fcred, 'ICI', fcstAddress)

           

            log['pred_pd'] = pdef

            log['pred_decision'] = result[0]

            log['raroc'] = raroc

            log['lgd'] = lgd

            log['expLoss'] = expLoss

            log.to_csv(logAddress + logName + '.csv', mode = 'a')

 

            st.subheader('Rentabilidad Esperada')

            md_expl = fr"""La rentabilidad ajustada por riesgo, $RaR$, de una operación depende de los intereses esperados y

            de las pérdidas que podrían ocurrir por incumplimiento y falta de cobertura en las garantías"""

            st.markdown(md_expl)

            md_ing   = fr""" El ingreso esperado de la operación,$\mathbb{{E}}(Ing_{{int}})$, es la suma de todos los intereses futuros,

            valorados en el presente: $\mathbb{{E}}(Ing_i)={yint:,.0f}\$$"""

            st.markdown(md_ing)

            md_lgd = fr'Pérdidas posibles por falta de cobertura en las garantías: $lgd={lgd:.1f}\%$'

            md_lgdNote = fr"""<small> La $lgd$ está calculada como $lgd_i=$ $\frac{{ \text{{Saldo castigado}} + \text{{Saldo en mora}} }} {{ \text{{Desembolsos castigados}} + \text{{Desembolsos en mora}}  }}$ para cada grupo de garantía $i$. A mayor recuperación de castigos y/o menor morosidad, menor $lgd$. </small> """

            st.markdown(md_lgd)

            st.markdown(md_lgdNote, unsafe_allow_html = True)

            md_loss  = fr"""La pérdida esperada es $\mathbb{{E}}(P)=\text{{Préstamo}}

                        \hskip{{1mm}}\cdot\hskip{{1mm}}{{pd}}\hskip{{1mm}}\cdot\hskip{{1mm}}{{lgd}}$"""

            md_loss2 = fr""" En esta operación: $\hskip{{6mm}}\mathbb{{E}}(P)={ead*-1:,.0f}\hskip{{0.5mm}}\cdot\hskip{{0.5mm}}

                        {pdef:.1f}\%\hskip{{0.5mm}}\cdot\hskip{{0.5mm}}{lgd:.1f}\%={expLoss:,.0f}\$$"""

            st.markdown(md_loss)

            st.markdown(md_loss2)

   

            md_fraction = fr"""La $RaR$ se calcula como: $RaR=$ $\frac{{ \text{{Ingreso esperado}} - \text{{Pérdida esperada}} - \text{{Costo financiero}} }} {{ \text{{Préstamo}} }}$"""

            md_fraction2 = fr"""En esta operación: $RaR = \frac{{ {yint:,.0f}\$ - {expLoss:,.0f}\$ - {costFin:,.0f}\$ }} {{ {ead*-1:,.0f}\$}} = {{ {raroc:.1f}\%}}$"""

            st.markdown(md_fraction)

            st.markdown(md_fraction2)

            # rarFig = result[5]

            # rarFig.add_shape(

            # go.layout.Shape(type='line', xref='x', yref='y',

            #                 x0=raroc, y0=0, x1=raroc, y1=500, line={ 'color':"red"}),

            # )

           

            # col1, mid, col2 = st.columns([20,1,20])

            # with col1:

            #     st.plotly_chart(rarFig)

            # with col2:

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(' ')

            #     st.write(fr'La $RaR$ de esta operación está marcada con la línea roja.')

            #     st.write('La zona verde denota operaciones de la mayor rentabilidad posible posible')

            #     st.write(fr'La zona amarilla denota operaciones con $RaR$ positiva, pero inferior a la $RaR$ de las operaciones más rentables')

            #     st.write(fr'La zona roja denota operaciones con $RaR$ negativa')

            #     st.write(fr'La zona negra denota operaciones con $RaR$ negativa y además inferior a la $RaR$ de las operaciones más riesgosas')

 

    elif active_tab == "Predicciones":

        #if Temp_process:

           

            dataRaw = fileInput(Temp)

            data    = delAss(dataRaw)

            dataI   = delImp(dataRaw)

            dataI['idpers'] = 'Cliente nuevo'

            if len(data) == 1:

                st.success('El cliente tiene datos válidos de historial de pago')

                result   = prediction(data, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(data)

                lgd      = lgdInput(data)

                sumTab   = summTable(data)

                figs     = figures(data)

                log      = logger(data)

                strAg    = data.ag[0]

                logName  = 'log_' + data.idci[0]

            else:

                st.error('El cliente es nuevo o no tiene un historial de pago válido')

                st.error('Se realizó una imputación del comportamiento de pago')

                result   = prediction(dataI, mlmodel, explData, yTestData, bdcTestData, idBDC, bdcCollaterals, lgdAddress)

                expYint  = amortization_table(dataI)

                lgd      = lgdInput(dataI)

                sumTab   = summTable(dataI)

                figs     = figures(dataI)

                log      = logger(dataI)

                strAg    = dataI.ag[0]

                logName  = 'log_' + dataI.idci[0]

   

            pdef     = result[1]

            expl     = result[2]

            pdef     = pdef*100

            lgd      = lgd*100

            ead      = expYint[2]

            expLoss  = (expYint[2]*-1)*(lgd/100)*(pdef/100)

            costFin  = expYint[2]*0.0255*-1

            yint     = expYint[0]*-1

            raroc    = (((expYint[0]*-1) - expLoss)/(ead*-1)*100)-2.55

            fcred    = figs[0]

            fcli     = figs[1]

            gphCred  = grapher(fcred, lineAddress)

            gphCli   = grapher(fcli, lineAddress)

            barCredSF  = barer(fcred, 'Sistema financiero', gphAddress)

            barCredCI  = barer(fcred, 'CIDRE IFD', gphAddress)

            barCredAG  = barer(fcred, strAg, gphAddress)

            barCliSF  = barer(fcli, 'Sistema financiero', gphAddress)

            barCliCI  = barer(fcli, 'CIDRE IFD', gphAddress)

            barCliAG  = barer(fcli, strAg, gphAddress)

            fcstCredSF  = fliner2(fcred, 'SF', fcstAddress2)

            fcstCredICI = fliner(fcred, 'ICI', fcstAddress)

           

            log['pred_pd'] = pdef

            log['pred_decision'] = result[0]

            log['raroc'] = raroc

            log['lgd'] = lgd

            log['expLoss'] = expLoss

            log.to_csv(logAddress + logName + '.csv', mode = 'a')

 

            st.subheader("Morosidad de actividades económicas en el sistema financiero")

            col1, mid, col2 = st.columns([20,1,20])

            with col1:

                st.write('CAEDEC destino:', fcred)

                st.plotly_chart(barCredAG)

                st.plotly_chart(gphCred)

            with col2:

                st.write('CAEDEC actividad:', fcli)

                st.plotly_chart(barCliAG)

                st.plotly_chart(gphCli)

            st.subheader("Pronósticos de morosidad para el destino del crédito")

            col1, mid, col2 = st.columns([20,1,20])

            with col1:

                st.write('Sistema financiero, CAEDEC destino:', fcred)

                st.plotly_chart(fcstCredSF)

            with col2:

                st.write('CIDRE IFD, CAEDEC destino:', fcred)

                st.plotly_chart(fcstCredICI)

 

            st.subheader("Estructura de calidad de cartera para el destino del crédito")

            col1, mid, col2 = st.columns([20,1,20])

            with col1:

                st.write('CAEDEC destino:', fcred)

                st.plotly_chart(barCredSF)

                st.plotly_chart(barCredCI)

            with col2:

                st.write('CAEDEC actividad:', fcli)

                st.plotly_chart(barCliSF)

                st.plotly_chart(barCliCI)

       

    #else:

    #    st.error("Something has gone terribly wrong.")

 

if __name__=='__main__':

    main()

 

# %%

 

 

 