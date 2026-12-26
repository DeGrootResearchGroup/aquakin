Unit x model table, HEAD, with 0.6.0 in brackets where it differs. The 'sbr: settles 0' rows are a dead probe (wrong attribute), not a result: SBRs were checked by solves (ver_compare.txt, kgsbr.py). TSS on asm3_2step*: its default XSS (1000) differs from its parts (1089.75).

## asm1
- oxygen: ['SO', 'g_O2/m³']
- TSS: 656.25
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 6
- takacs TSS counted, default list: 656.25
- takacs TSS counted, own particulates: 656.25
- primary default list: all
- ideal default list: all
- thickener 5 %, default: underflow 5.00 %
- thickener 5 %, own particulates: underflow 5.00 %
- digester: ok

## asm1_ammonia_limitation
- oxygen: ['SO', 'g_O2/m³']
- TSS: 656.25
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 6
- takacs TSS counted, default list: 656.25
- takacs TSS counted, own particulates: 656.25
- primary default list: all
- ideal default list: all
- thickener 5 %, default: underflow 5.00 %
- thickener 5 %, own particulates: underflow 5.00 %
- digester: ok

## asmn_n2o
- oxygen: ['SO', 'g_O2/m³']
- TSS: 637.5   [0.6.0: None]
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 7
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_A'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SND', 'S
- takacs TSS counted, own particulates: 656.25
- primary default list: refused: settling species ['XB_A'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SND', 'SNH', 'SNH2OH', 'SNO', 'S
- ideal default list: refused: particulate species ['XB_A'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SND', 'SNH', 'SNH2OH', 'SNO',
- thickener 5 %, default: refused: settling species ['XB_A'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SND', 'SNH', 'SNH2OH', 'SNO', 'S
- thickener 5 %, own particulates: refused: TSS species ['XB_A'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SND', 'SNH', 'SNH2OH', 'SNO', 'SNO2',
- digester: ok

## asm2d
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 4299.5
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 10
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF
- takacs TSS counted, own particulates: 8304.5
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 'SNO3', 'SO2
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm2d_chemp
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 4299.5
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 10
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF
- takacs TSS counted, own particulates: 8304.5
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SA', 'SALK', 'SF', 'SI', 'SN2', 'SNH4', 'SNO3', 'SO2
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm2d_tud
- oxygen: ['SO', 'g_O2/m³']
- TSS: 4450.7
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 9
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SF', 'SHCO
- takacs TSS counted, own particulates: 8635.7
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SF', 'SHCO', 'SI', 'SN2', 'SNH', '
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SF', 'SHCO', 'SI', 'SN2', 'SNH'
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SA', 'SF', 'SHCO', 'SI', 'SN2', 'SNH', '
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SA', 'SF', 'SHCO', 'SI', 'SN2', 'SNH', 'SNO', 'SO', 
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 746.2
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 6
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 1552.45
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNOX', 'SO2
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNOX', '
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNOX', 'SO2
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNOX', 'SO2', 'SS', 'XA
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_2step
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 1000.0
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 7
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 2203.75
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', '
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO3', 'SO2', '
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_2step_anammox
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 1000.0
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 8
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 2213.75
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', '
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO3', 'SO2', '
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_2step_comammox
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 1000.0
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 8
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 2213.75
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', '
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SNH4', 'SNO2', 'SNO3', 'SO2', '
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_2step_n2o
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 1000.0
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 7
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 2203.75
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'S
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH',
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'S
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'SNH4', 'SNO',
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_2step_n2o_nhx
- oxygen: ['SO2', 'g_O2/m³']
- TSS: 1000.0
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 7
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN
- takacs TSS counted, own particulates: 2203.75
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'S
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH',
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'S
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SALK', 'SI', 'SN2', 'SN2O', 'SNH2OH', 'SNH4', 'SNO',
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## asm3_biop
- oxygen: ['SO', 'g_O2/m³']
- TSS: 4299.5
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 9
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SHCO', 'SI', 'SN
- takacs TSS counted, own particulates: 8304.5
- primary default list: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SHCO', 'SI', 'SN2', 'SNH4', 'SNO', 'SO',
- ideal default list: refused: particulate species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SHCO', 'SI', 'SN2', 'SNH4', 'SNO', 'S
- thickener 5 %, default: refused: settling species ['XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SHCO', 'SI', 'SN2', 'SNH4', 'SNO', 'SO',
- thickener 5 %, own particulates: refused: TSS species ['XB_H', 'XB_A', 'XP'] not in model species ['SHCO', 'SI', 'SN2', 'SNH4', 'SNO', 'SO', 'SPO4', 'SS
- thickener 5 %, own + state: underflow 6.67 %   [0.6.0: -]
- digester: ok

## wats_sewer
- oxygen: ['S_O', 'gO2/m³']
- TSS: 239.02500000000003   [0.6.0: None]
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 4
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_B'
- takacs TSS counted, own particulates: 318.7
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_B', 'S_CO2', 'S_H2', 'S_I'
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_B', 'S_CO2', 'S_H2', 'S
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_B', 'S_CO2', 'S_H2', 'S_I'
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['S_B', 'S_CO2', 'S_H2', 'S_I', 'S_NH', 'S
- digester: ok

## adm1
- oxygen: None
- TSS: 15.3327   [0.6.0: None]
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 12
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_I'
- takacs TSS counted, own particulates: 20443.6
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_I', 'S_IC', 'S_IN', 'S_aa'
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_I', 'S_IC', 'S_IN', 'S_
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_I', 'S_IC', 'S_IN', 'S_aa'
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['S_I', 'S_IC', 'S_IN', 'S_aa', 'S_ac', 'S
- digester: ok

## precipitation_struvite_calcite
- oxygen: None
- TSS: None
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ['ok', "warn: IFASUnit 'u': no carried particulate of model 'precipitation_struvite_calcite' declares CO"]   [0.6.0: ok]
- sbr: settles 0 of 2
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Ca
- takacs TSS counted, own particulates: 0.0
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Ca', 'S_IC', 'S_Mg', 'S_NH
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Ca', 'S_IC', 'S_Mg', 'S
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Ca', 'S_IC', 'S_Mg', 'S_NH
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['S_Ca', 'S_IC', 'S_Mg', 'S_NH', 'S_PO4', 
- digester: ok

## precipitation_metal_phosphate
- oxygen: None
- TSS: None
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ['ok', "warn: IFASUnit 'u': no carried particulate of model 'precipitation_metal_phosphate' declares COD"]   [0.6.0: ok]
- sbr: settles 0 of 4
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Al
- takacs TSS counted, own particulates: 0.0
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Al', 'S_Fe3', 'S_PO4', 'X_
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Al', 'S_Fe3', 'S_PO4', 
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['S_Al', 'S_Fe3', 'S_PO4', 'X_
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['S_Al', 'S_Fe3', 'S_PO4', 'X_AlOH3', 'X_A
- digester: ok

## ozone_bromate
- oxygen: None
- TSS: None
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 0
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-'
- takacs TSS counted, own particulates: refused: Indexer must have integer or boolean type, got indexer with type float64
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'CO3   [0.6.0: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'HOB]
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-', 'BrO2-', 'BrO3-', '
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'CO3   [0.6.0: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'HOB]
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'CO3rad', 'C_T',   [0.6.0: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['Br-', 'BrO2-', 'BrO3-', 'HOBr', 'O3', 'O]
- digester: ok

## uv_h2o2
- oxygen: None
- TSS: None
- cstr default species: refused: 'u' aeration species 'SO' is not in the model.
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 0
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['CO3r   [0.6.0: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['H2O2]
- takacs TSS counted, own particulates: refused: Indexer must have integer or boolean type, got indexer with type float64
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['CO3rad', 'C_T', 'H2O2', 'HO2   [0.6.0: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['H2O2', 'OH', 'products', 'ta]
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['CO3rad', 'C_T', 'H2O2', '   [0.6.0: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['H2O2', 'OH', 'products', ]
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['CO3rad', 'C_T', 'H2O2', 'HO2   [0.6.0: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['H2O2', 'OH', 'products', 'ta]
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['CO3rad', 'C_T', 'H2O2', 'HO2', 'OH', 'pr   [0.6.0: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['H2O2', 'OH', 'products', 'target']]
- digester: ok

## asm1x
- oxygen: ['SO', 'g_O2/m³']
- TSS: 731.25   [0.6.0: 656.25]
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 7
- takacs TSS counted, default list: 656.25
- takacs TSS counted, own particulates: 756.25
- primary default list: left out: XB_X
- ideal default list: left out: XB_X
- thickener 5 %, default: underflow 5.01 %   [0.6.0: underflow 5.00 %]
- thickener 5 %, own particulates: underflow 5.57 %   [0.6.0: underflow 5.00 %]
- digester: ok

## kgm
- oxygen: ['SO', 'kgO2/m³']
- TSS: 1.5   [0.6.0: None]
- cstr default species: ok
- mbr rejects: all
- ifas: ok
- sbr: settles 0 of 1
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO',
- takacs TSS counted, own particulates: 2000.0
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['SO', 'SS', 'XB']
- digester: ok

## mol1
- oxygen: ['SO', 'mol/m³']
- TSS: None
- cstr default species: ok
- mbr rejects: all
- ifas: ['ok', "warn: IFASUnit 'u': no carried particulate of model 'mol1' declares COD units, so the film's den"]   [0.6.0: ok]
- sbr: settles 0 of 1
- takacs TSS counted, default list: refused: TakacsClarifier 'u': particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO',
- takacs TSS counted, own particulates: 50.0
- primary default list: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- ideal default list: refused: particulate species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- thickener 5 %, default: refused: settling species ['XS', 'XI', 'XB_H', 'XB_A', 'XP', 'XND'] not in model species ['SO', 'SS', 'XB']
- thickener 5 %, own particulates: refused: TSS species ['XS', 'XI', 'XB_H', 'XB_A', 'XP'] not in model species ['SO', 'SS', 'XB']
- digester: ok
