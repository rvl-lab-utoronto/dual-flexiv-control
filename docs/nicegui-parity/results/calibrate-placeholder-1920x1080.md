# calibrate-placeholder @ 1920x1080

- layout nodes compared: **185**
- within 2px on x, y, width and height: **37**
- largest difference: **1014.9px**
- computed font, colour, background, opacity, padding, border and radius differences: **17**
- nodes only in Streamlit: **212**, only in NiceGUI: **0**

## Nodes off by more than 2px

| node | Streamlit (x,y w×h) | NiceGUI (x,y w×h) | Δx | Δy | Δw | Δh |
|---|---|---|---:|---:|---:|---:|
| `/stVerticalBlock#1` | 80,24 1760×2234.8 | 80,24 1760×1293.3 | 0 | 0 | 0 | -941.5 |
| `/stLayoutWrapper#1` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stVerticalBlock#1` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stLayoutWrapper#1` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stHorizontalBlock#1` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stColumn#1` | 80,56 408×2202.8 | 80,56 408×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stVerticalBlock#2` | 80,56 408×2202.8 | 80,56 408×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stLayoutWrapper#2` | 80,56 408×2202.8 | 80,56 408×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_left_column/stVerticalBlock#1` | 80,56 408×2202.8 | 80,56 408×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_left_column/stElementContainer#1` | 80,166.4 408×104 | 80,166.4 408×162 | 0 | 0 | 0 | 58 |
| `dashboard_left_column/stAlert#1` | 80,166.4 408×104 | 80,1181.3 408×80 | 0 | 1014.9 | 0 | -24 |
| `dashboard_left_column/stAlertContainer#1` | 80,166.4 408×104 | 80,1181.3 408×80 | 0 | 1014.9 | 0 | -24 |
| `dashboard_left_column/stMarkdownContainer#1` | 124,182.4 348×88 | 80,344.4 408×65 | -44 | 162 | 60 | -23 |
| `dashboard_left_column/stLayoutWrapper#1` | 80,286.4 408×983.5 | 80,409.4 408×175.2 | 0 | 123 | 0 | -808.3 |
| `dashboard_left_column/stVerticalBlock#2` | 80,286.4 408×983.5 | 80,790.9 125.3×374.3 | 0 | 504.5 | -282.7 | -609.2 |
| `dashboard_left_column/stElementContainer#2` | 80,286.4 408×44.8 | 80,344.4 408×49 | 0 | 58 | 0 | 4.2 |
| `dashboard_left_column/stElementContainer#3` | 80,504.7 408×22.4 | 96,806.9 93.3×65.6 | 16 | 302.2 | -314.7 | 43.2 |
| `dashboard_left_column/stElementContainer#4` | 80,543.1 408×22.4 | 96,944.5 69.5×204.8 | 16 | 401.4 | -338.5 | 182.4 |
| `dashboard_left_column/stLayoutWrapper#2` | 80,581.5 408×40 | 80,600.5 408×174.4 | 0 | 19 | 0 | 134.4 |
| `dashboard_left_column/stHorizontalBlock#1` | 80,581.5 408×40 | 80,790.9 408×374.3 | 0 | 209.4 | 0 | 334.3 |
| `dashboard_left_column/stColumn#1` | 80,581.5 125.3×40 | 80,790.9 125.3×374.3 | 0 | 209.4 | 0 | 334.3 |
| `dashboard_left_column/stVerticalBlock#3` | 80,581.5 125.3×40 | 80,790.9 125.3×374.3 | 0 | 209.4 | 0 | 334.3 |
| `dashboard_left_column/stColumn#2` | 221.3,581.5 125.3×40 | 96,944.5 69.5×204.8 | -125.3 | 363 | -55.8 | 164.8 |
| `dashboard_left_column/stVerticalBlock#4` | 221.3,581.5 125.3×40 | 96,944.5 93.3×204.8 | -125.3 | 363 | -32 | 164.8 |
| `dashboard_left_column/stColumn#3` | 362.7,581.5 125.3×40 | 181.5,1026.9 7.8×40 | -181.2 | 445.4 | -117.5 | 0 |
| `dashboard_left_column/stVerticalBlock#5` | 362.7,581.5 125.3×40 | 96,944.5 69.5×204.8 | -266.7 | 363 | -55.8 | 164.8 |
| `dashboard_left_column/stLayoutWrapper#3` | 80,637.5 408×40 | 80,790.9 408×374.3 | 0 | 153.4 | 0 | 334.3 |
| `dashboard_left_column/stExpander#1` | 80,637.5 408×40 | 80,1277.3 408×40 | 0 | 639.8 | 0 | 0 |
| `dashboard_left_column/stMarkdownContainer#2` | 117,646.3 279.9×22.4 | 96,806.9 93.3×81.6 | -21 | 160.6 | -186.6 | 59.2 |
| `dashboard_left_column/stVerticalBlock#6` | 97,693.5 374×436.8 | 181.5,1026.9 16×40 | 84.5 | 333.4 | -358 | -396.8 |
| `dashboard_left_column/stElementContainer#5` | 97,693.5 374×44.8 | 378.7,806.9 93.3×65.6 | 281.7 | 113.4 | -280.7 | 20.8 |
| `dashboard_left_column/stLayoutWrapper#4` | 97,754.3 374×40 | 80,790.9 125.3×374.3 | -17 | 36.6 | -248.7 | 334.3 |
| `dashboard_left_column/stHorizontalBlock#2` | 97,754.3 374×40 | 96,806.9 93.3×121.6 | -1 | 52.6 | -280.7 | 81.6 |
| `dashboard_left_column/stColumn#4` | 97,754.3 213.7×40 | 221.3,790.9 125.3×374.3 | 124.3 | 36.6 | -88.4 | 334.3 |
| `dashboard_left_column/stVerticalBlock#7` | 97,754.3 213.7×40 | 221.3,790.9 125.3×374.3 | 124.3 | 36.6 | -88.4 | 334.3 |
| `dashboard_left_column/stElementContainer#6` | 97,754.3 213.7×25.6 | 378.7,944.5 93.3×76.8 | 281.7 | 190.2 | -120.4 | 51.2 |
| `dashboard_left_column/stMarkdownContainer#3` | 97,754.3 213.7×41.6 | 96,944.5 69.5×220.8 | -1 | 190.2 | -144.2 | 179.2 |
| `dashboard_left_column/stColumn#5` | 326.7,754.3 64.1×40 | 362.7,790.9 125.3×374.3 | 36 | 36.6 | 61.2 | 334.3 |
| `dashboard_left_column/stVerticalBlock#8` | 326.7,754.3 64.1×40 | 362.7,790.9 125.3×374.3 | 36 | 36.6 | 61.2 | 334.3 |
| `dashboard_left_column/stVerticalBlock#9` | 406.9,754.3 64.1×40 | 362.7,790.9 125.3×339.2 | -44.2 | 36.6 | 61.2 | 299.2 |
| `dashboard_left_column/stLayoutWrapper#5` | 97,810.3 374×40 | 96,806.9 93.3×121.6 | -1 | -3.4 | -280.7 | 81.6 |
| `dashboard_left_column/stHorizontalBlock#3` | 97,810.3 374×40 | 96,944.5 93.3×204.8 | -1 | 134.2 | -280.7 | 164.8 |
| `dashboard_left_column/stVerticalBlock#10` | 97,810.3 213.7×40 | 378.7,944.5 93.3×169.6 | 281.7 | 134.2 | -120.4 | 129.6 |
| `dashboard_left_column/stElementContainer#7` | 97,810.3 213.7×25.6 | 378.7,1037.3 93.3×76.8 | 281.7 | 227 | -120.4 | 51.2 |
| `dashboard_left_column/stMarkdownContainer#4` | 97,810.3 213.7×41.6 | 378.7,806.9 93.3×81.6 | 281.7 | -3.4 | -120.4 | 40 |
| `dashboard_left_column/stVerticalBlock#11` | 326.7,810.3 64.1×40 | 80,1181.3 408×80 | -246.7 | 371 | 343.9 | 40 |
| `dashboard_left_column/stVerticalBlock#12` | 406.9,810.3 64.1×40 | 97,1333.3 374×25.6 | -309.9 | 523 | 309.9 | -14.4 |
| `dashboard_left_column/stLayoutWrapper#6` | 97,866.3 374×40 | 96,944.5 93.3×204.8 | -1 | 78.2 | -280.7 | 164.8 |
| `dashboard_left_column/stHorizontalBlock#4` | 97,866.3 374×40 | 378.7,806.9 93.3×121.6 | 281.7 | -59.4 | -280.7 | 81.6 |
| `dashboard_left_column/stElementContainer#8` | 97,866.3 213.7×25.6 | 80,1181.3 408×80 | -17 | 315 | 194.3 | 54.4 |
| `dashboard_left_column/stMarkdownContainer#5` | 97,866.3 213.7×41.6 | 378.7,944.5 93.3×92.8 | 281.7 | 78.2 | -120.4 | 51.2 |
| `dashboard_left_column/stLayoutWrapper#7` | 97,922.3 374×40 | 96,944.5 93.3×204.8 | -1 | 22.2 | -280.7 | 164.8 |
| `dashboard_left_column/stElementContainer#9` | 97,922.3 213.7×25.6 | 97,1333.3 328.4×25.6 | 0 | 411 | 114.7 | 0 |
| `dashboard_left_column/stMarkdownContainer#6` | 97,922.3 213.7×41.6 | 378.7,1037.3 93.3×92.8 | 281.7 | 115 | -120.4 | 51.2 |
| `dashboard_left_column/stLayoutWrapper#8` | 97,978.3 374×40 | 221.3,790.9 125.3×276.8 | 124.3 | -187.4 | -248.7 | 236.8 |
| `dashboard_left_column/stMarkdownContainer#7` | 97,978.3 213.7×41.6 | 124,1197.3 348×64 | 27 | 219 | 134.3 | 22.4 |
| `dashboard_left_column/stLayoutWrapper#9` | 97,1034.3 374×40 | 362.7,790.9 125.3×339.2 | 265.7 | -243.4 | -248.7 | 299.2 |
| `dashboard_left_column/stMarkdownContainer#8` | 97,1034.3 213.7×41.6 | 117,1286.1 60.3×22.4 | 20 | 251.8 | -153.4 | -19.2 |
| `dashboard_left_column/stLayoutWrapper#10` | 97,1090.3 374×40 | 378.7,806.9 93.3×121.6 | 281.7 | -283.4 | -280.7 | 81.6 |
| `dashboard_left_column/stLayoutWrapper#11` | 80,800.1 408×40 | 378.7,944.5 93.3×169.6 | 298.7 | 144.4 | -314.7 | 129.6 |
| `dashboard_left_column/stLayoutWrapper#12` | 80,1229.9 408×40 | 80,1181.3 408×80 | 0 | -48.6 | 0 | 40 |
| `dashboard_left_column/stLayoutWrapper#13` | 80,1350.9 408×175.2 | 80,1277.3 408×40 | 0 | -73.6 | 0 | -135.2 |
| `sidebar_platform_controls/stVerticalBlock#1` | 80,1350.9 408×175.2 | 80,409.4 408×175.2 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#1` | 80,1350.9 408×79.6 | 80,409.4 408×79.6 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_primary_row/stHorizontalBlock#1` | 80,1350.9 408×79.6 | 80,409.4 408×79.6 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_primary_row/stLayoutWrapper#1` | 80,1350.9 252.7×79.6 | 80,409.4 252.7×79.6 | 0 | -941.5 | 0 | 0 |
| `rig_status_card/stHorizontalBlock#1` | 80,1350.9 252.7×67.6 | 80,409.4 252.7×67.6 | 0 | -941.5 | 0 | 0 |
| `rig_status_card/stElementContainer#1` | 97,1371.9 159.2×25.6 | 97,430.4 159.2×25.6 | 0 | -941.5 | 0 | 0 |
| `rig_status_card/stMarkdownContainer#1` | 97,1371.9 159.2×41.6 | 97,430.4 159.2×41.6 | 0 | -941.5 | 0 | 0 |
| `edit_rig_yaml/stElementContainer#1` | 272.2,1364.7 43.5×40 | 272.2,423.2 43.5×40 | 0 | -941.5 | 0 | 0 |
| `edit_rig_yaml/stButton#1` | 272.2,1364.7 43.5×40 | 272.2,423.2 43.5×40 | 0 | -941.5 | 0 | 0 |
| `edit_rig_yaml/stBaseButton-secondary#1` | 272.2,1364.7 43.5×40 | 272.2,423.2 43.5×40 | 0 | -941.5 | 0 | 0 |
| `edit_rig_yaml/stMarkdownContainer#1` | 285.2,1373.5 17.5×22.4 | 285.2,432 17.5×22.4 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_primary_row/stLayoutWrapper#2` | 417.5,1350.9 70.5×79.6 | 417.5,409.4 70.5×79.6 | 0 | -941.5 | 0 | 0 |
| `platform_restart_card/stHorizontalBlock#1` | 417.5,1350.9 70.5×67.6 | 417.5,409.4 70.5×67.6 | 0 | -941.5 | 0 | 0 |
| `restart_platform_from_desktop/stElementContainer#1` | 434.5,1364.7 36.5×40 | 434.5,423.2 36.5×40 | 0 | -941.5 | 0 | 0 |
| `restart_platform_from_desktop/stButton#1` | 434.5,1364.7 36.5×40 | 434.5,423.2 36.5×40 | 0 | -941.5 | 0 | 0 |
| `restart_platform_from_desktop/stBaseButton-secondary#1` | 434.5,1364.7 36.5×40 | 434.5,423.2 36.5×40 | 0 | -941.5 | 0 | 0 |
| `restart_platform_from_desktop/stMarkdownContainer#1` | 446.5,1377.7 12.5×14 | 446.5,436.2 12.5×14 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#2` | 80,1446.5 408×79.6 | 80,505 408×79.6 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_controls/stVerticalBlock#2` | 80,1446.5 408×79.6 | 80,505 408×79.6 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#3` | 80,1446.5 408×79.6 | 80,505 408×79.6 | 0 | -941.5 | 0 | 0 |
| `cluster_status_bar/stHorizontalBlock#1` | 80,1446.5 408×67.6 | 80,505 408×67.6 | 0 | -941.5 | 0 | 0 |
| `cluster_status_bar/stElementContainer#1` | 97,1467.5 16×25.6 | 97,526 16×25.6 | 0 | -941.5 | 0 | 0 |
| `cluster_status_bar/stMarkdownContainer#1` | 97,1467.5 16×41.6 | 97,526 16×41.6 | 0 | -941.5 | 0 | 0 |
| `training_host/stElementContainer#1` | 129,1460.3 180×40 | 129,518.8 180×40 | 0 | -941.5 | 0 | 0 |
| `training_host/stSelectbox#1` | 129,1460.3 180×40 | 129,518.8 180×40 | 0 | -941.5 | 0 | 0 |
| `cluster_user/stElementContainer#1` | 325,1460.3 300×40 | 325,518.8 300×40 | 0 | -941.5 | 0 | 0 |
| `cluster_user/stSelectbox#1` | 325,1460.3 300×40 | 325,518.8 300×40 | 0 | -941.5 | 0 | 0 |
| `cluster_connect/stElementContainer#1` | 641,1460.3 74.8×40 | 641,518.8 74.8×40 | 0 | -941.5 | 0 | 0 |
| `cluster_connect/stButton#1` | 641,1460.3 74.8×40 | 641,518.8 74.8×40 | 0 | -941.5 | 0 | 0 |
| `cluster_connect/stBaseButton-secondary#1` | 641,1460.3 74.8×40 | 641,518.8 74.8×40 | 0 | -941.5 | 0 | 0 |
| `cluster_connect/stMarkdownContainer#1` | 654,1469.1 48.8×22.4 | 654,527.5 48.8×22.4 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stVerticalBlock#1` | 80,1542.1 408×174.4 | 80,600.5 408×174.4 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stElementContainer#1` | 96,1558.1 376×25.6 | 96,616.5 376×25.6 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stMarkdownContainer#1` | 96,1558.1 376×41.6 | 96,616.5 376×41.6 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stElementContainer#2` | 96,1599.7 376×44.8 | 96,658.1 376×44.8 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stCaptionContainer#1` | 96,1599.7 376×60.8 | 96,658.1 376×60.8 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stLayoutWrapper#1` | 96,1660.5 376×40 | 96,718.9 376×40 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stHorizontalBlock#1` | 96,1660.5 376×40 | 96,718.9 376×40 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stColumn#1` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stVerticalBlock#2` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `stop_session_services/stElementContainer#1` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `stop_session_services/stButton#1` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `stop_session_services/stBaseButton-secondary#1` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `stop_session_services/stMarkdownContainer#1` | 143.9,1669.3 84.3×22.4 | 143.9,727.7 84.3×22.4 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stColumn#2` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `session_service_controls/stVerticalBlock#3` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_session_services/stElementContainer#1` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_session_services/stButton#1` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_session_services/stBaseButton-secondary#1` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_session_services/stMarkdownContainer#1` | 331,1669.3 102×22.4 | 331,727.7 102×22.4 | 0 | -941.6 | 0 | 0 |
| `restart_follower_services/stElementContainer#1` | 96,1830 37.7×40 | 96,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_follower_services/stButton#1` | 96,1830 37.7×40 | 96,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_follower_services/stBaseButton-secondary#1` | 96,1830 37.7×40 | 96,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_follower_services/stMarkdownContainer#1` | 109,1838.8 11.7×22.4 | 109,897.3 11.7×22.4 | 0 | -941.5 | 0 | 0 |
| `arm_reconnect--right/stElementContainer#1` | 181.5,1968.4 16×40 | 181.5,1026.9 16×40 | 0 | -941.5 | 0 | 0 |
| `arm_reconnect--right/stButton#1` | 181.5,1968.4 16×40 | 181.5,1026.9 16×40 | 0 | -941.5 | 0 | 0 |
| `arm_reconnect--right/stBaseButton-secondary#1` | 171.5,1968.4 26×40 | 171.5,1026.9 26×40 | 0 | -941.5 | 0 | 0 |
| `arm_reconnect--right/stMarkdownContainer#1` | 184.5,1977.2 0×22.4 | 184.5,1035.7 0×22.4 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stVerticalBlock#1` | 221.3,1732.5 125.3×276.8 | 221.3,790.9 125.3×276.8 | 0 | -941.6 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#1` | 237.3,1748.5 93.3×121.6 | 237.3,806.9 93.3×121.6 | 0 | -941.6 | 0 | 0 |
| `factr_status_section/stHorizontalBlock#1` | 237.3,1748.5 93.3×121.6 | 237.3,806.9 93.3×121.6 | 0 | -941.6 | 0 | 0 |
| `factr_status_section/stElementContainer#1` | 237.3,1748.5 93.3×65.6 | 237.3,806.9 93.3×65.6 | 0 | -941.6 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#1` | 237.3,1748.5 93.3×81.6 | 237.3,806.9 93.3×81.6 | 0 | -941.6 | 0 | 0 |
| `restart_factr_services/stElementContainer#1` | 237.3,1830 37.7×40 | 237.3,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_factr_services/stButton#1` | 237.3,1830 37.7×40 | 237.3,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_factr_services/stBaseButton-secondary#1` | 237.3,1830 37.7×40 | 237.3,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_factr_services/stMarkdownContainer#1` | 250.3,1838.8 11.7×22.4 | 250.3,897.3 11.7×22.4 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#2` | 237.3,1886 93.3×107.2 | 237.3,944.5 93.3×107.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stVerticalBlock#2` | 237.3,1886 93.3×107.2 | 237.3,944.5 93.3×107.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#3` | 237.3,1886 93.3×107.2 | 237.3,944.5 93.3×107.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stHorizontalBlock#2` | 237.3,1886 93.3×107.2 | 237.3,944.5 93.3×107.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stElementContainer#2` | 237.3,1886 93.3×51.2 | 237.3,944.5 93.3×51.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#2` | 237.3,1886 93.3×67.2 | 237.3,944.5 93.3×67.2 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#4` | 237.3,1953.2 66.2×40 | 237.3,1011.7 66.2×40 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stPopover#1` | 237.3,1953.2 66.2×40 | 237.3,1011.7 66.2×40 | 0 | -941.5 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#3` | 250.3,1962 27.2×22.4 | 250.3,1020.5 27.2×22.4 | 0 | -941.5 | 0 | 0 |
| `restart_camera_services/stElementContainer#1` | 378.7,1830 37.7×40 | 378.7,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_camera_services/stButton#1` | 378.7,1830 37.7×40 | 378.7,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_camera_services/stBaseButton-secondary#1` | 378.7,1830 37.7×40 | 378.7,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_camera_services/stMarkdownContainer#1` | 391.7,1838.8 11.7×22.4 | 391.7,897.3 11.7×22.4 | 0 | -941.5 | 0 | 0 |
| `dashboard_outer_columns/stColumn#2` | 552,56 1288×2202.8 | 552,56 1288×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stVerticalBlock#3` | 552,56 1288×2202.8 | 552,56 1288×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns/stLayoutWrapper#3` | 552,56 1288×2202.8 | 552,56 1288×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_right_column/stVerticalBlock#1` | 552,56 1288×2202.8 | 552,56 1288×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_right_column/stLayoutWrapper#1` | 552,128 1288×2130.8 | 552,128 1288×1189.3 | 0 | 0 | 0 | -941.5 |
| `viewer_outer_columns/stVerticalBlock#1` | 552,128 1288×2130.8 | 552,128 1288×1189.3 | 0 | 0 | 0 | -941.5 |

## Style differences

| node | property | Streamlit | NiceGUI |
|---|---|---|---|
| `dashboard_left_column/stAlertContainer#1` | color | rgb(255, 255, 194) | rgb(61, 157, 243) |
| `dashboard_left_column/stAlertContainer#1` | bg | rgba(255, 255, 18, 0.2) | rgba(61, 157, 243, 0.2) |
| `dashboard_left_column/stAlertContainer#1` | border | 0px none rgb(255, 255, 194) | 0px none rgb(61, 157, 243) |
| `dashboard_left_column/stMarkdownContainer#1` | font | 16px/400 24px "Source Sans" | 16px/400 25.6px "Source Sans" |
| `dashboard_left_column/stMarkdownContainer#1` | color | rgb(255, 255, 194) | rgb(250, 250, 250) |
| `dashboard_left_column/stMarkdownContainer#1` | border | 0px none rgb(255, 255, 194) | 0px none rgb(250, 250, 250) |
| `dashboard_left_column/stVerticalBlock#3` | padding | 0px | 15px |
| `dashboard_left_column/stVerticalBlock#3` | border | 0px none rgb(250, 250, 250) | 1px solid rgba(250, 250, 250, 0.2) |
| `dashboard_left_column/stVerticalBlock#3` | radius | 0px | 8px |
| `dashboard_left_column/stMarkdownContainer#2` | font | 14px/400 22.4px "Source Sans" | 16px/400 25.6px "Source Sans" |
| `dashboard_left_column/stVerticalBlock#9` | padding | 0px | 15px |
| `dashboard_left_column/stVerticalBlock#9` | border | 0px none rgb(250, 250, 250) | 1px solid rgba(250, 250, 250, 0.2) |
| `dashboard_left_column/stVerticalBlock#9` | radius | 0px | 8px |
| `dashboard_left_column/stMarkdownContainer#7` | font | 16px/400 25.6px "Source Sans" | 16px/400 24px "Source Sans" |
| `dashboard_left_column/stMarkdownContainer#7` | color | rgb(250, 250, 250) | rgb(61, 157, 243) |
| `dashboard_left_column/stMarkdownContainer#7` | border | 0px none rgb(250, 250, 250) | 0px none rgb(61, 157, 243) |
| `dashboard_left_column/stMarkdownContainer#8` | font | 16px/400 25.6px "Source Sans" | 14px/400 22.4px "Source Sans" |

## Only in Streamlit

- `dashboard_left_column/stCaptionContainer#1`
- `calib_pose--right/stElementContainer#1`
- `calib_pose--right/stMarkdownContainer#1`
- `calib_pose--right/stMarkdownContainer#2`
- `calib_pose--right/stMarkdownContainer#3`
- `calib_pose--right/stMarkdownContainer#4`
- `calib_pose--right/stMarkdownContainer#5`
- `calib_pose--right/stMarkdownContainer#6`
- `dashboard_left_column/stCaptionContainer#2`
- `dashboard_left_column/stCaptionContainer#3`
- `calib_pcap--right/stElementContainer#1`
- `calib_pcap--right/stButton#1`
- `calib_pcap--right/stBaseButton-secondary#1`
- `calib_pcap--right/stMarkdownContainer#1`
- `calib_solve--right/stElementContainer#1`
- `calib_solve--right/stButton#1`
- `calib_solve--right/stBaseButton-secondary#1`
- `calib_solve--right/stMarkdownContainer#1`
- `calib_pclear--right/stElementContainer#1`
- `calib_pclear--right/stButton#1`
- `calib_pclear--right/stBaseButton-secondary#1`
- `calib_pclear--right/stMarkdownContainer#1`
- `dashboard_left_column/stCaptionContainer#4`
- `calib_cap--right--0/stElementContainer#1`
- `calib_cap--right--0/stButton#1`
- `calib_cap--right--0/stBaseButton-secondary#1`
- `calib_cap--right--0/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#6`
- `calib_flip--right--0/stElementContainer#1`
- `calib_flip--right--0/stButton#1`
- `calib_flip--right--0/stBaseButton-secondary#1`
- `calib_flip--right--0/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#7`
- `dashboard_left_column/stColumn#8`
- `calib_cap--right--1/stElementContainer#1`
- `calib_cap--right--1/stButton#1`
- `calib_cap--right--1/stBaseButton-secondary#1`
- `calib_cap--right--1/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#9`
- `calib_flip--right--1/stElementContainer#1`
- `calib_flip--right--1/stButton#1`
- `calib_flip--right--1/stBaseButton-secondary#1`
- `calib_flip--right--1/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#10`
- `dashboard_left_column/stVerticalBlock#13`
- `dashboard_left_column/stColumn#11`
- `dashboard_left_column/stVerticalBlock#14`
- `calib_cap--right--2/stElementContainer#1`
- `calib_cap--right--2/stButton#1`
- `calib_cap--right--2/stBaseButton-secondary#1`
- `calib_cap--right--2/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#12`
- `dashboard_left_column/stVerticalBlock#15`
- `calib_flip--right--2/stElementContainer#1`
- `calib_flip--right--2/stButton#1`
- `calib_flip--right--2/stBaseButton-secondary#1`
- `calib_flip--right--2/stMarkdownContainer#1`
- `dashboard_left_column/stHorizontalBlock#5`
- `dashboard_left_column/stColumn#13`
- `dashboard_left_column/stVerticalBlock#16`
- `dashboard_left_column/stColumn#14`
- `dashboard_left_column/stVerticalBlock#17`
- `calib_cap--right--3/stElementContainer#1`
- `calib_cap--right--3/stButton#1`
- `calib_cap--right--3/stBaseButton-secondary#1`
- `calib_cap--right--3/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#15`
- `dashboard_left_column/stVerticalBlock#18`
- `calib_flip--right--3/stElementContainer#1`
- `calib_flip--right--3/stButton#1`
- `calib_flip--right--3/stBaseButton-secondary#1`
- `calib_flip--right--3/stMarkdownContainer#1`
- `dashboard_left_column/stHorizontalBlock#6`
- `dashboard_left_column/stColumn#16`
- `dashboard_left_column/stVerticalBlock#19`
- `dashboard_left_column/stElementContainer#10`
- `dashboard_left_column/stColumn#17`
- `dashboard_left_column/stVerticalBlock#20`
- `calib_cap--right--4/stElementContainer#1`
- `calib_cap--right--4/stButton#1`
- `calib_cap--right--4/stBaseButton-secondary#1`
- `calib_cap--right--4/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#18`
- `dashboard_left_column/stVerticalBlock#21`
- `calib_flip--right--4/stElementContainer#1`
- `calib_flip--right--4/stButton#1`
- `calib_flip--right--4/stBaseButton-secondary#1`
- `calib_flip--right--4/stMarkdownContainer#1`
- `dashboard_left_column/stHorizontalBlock#7`
- `dashboard_left_column/stColumn#19`
- `dashboard_left_column/stVerticalBlock#22`
- `dashboard_left_column/stElementContainer#11`
- `dashboard_left_column/stColumn#20`
- `dashboard_left_column/stVerticalBlock#23`
- `calib_cap--right--5/stElementContainer#1`
- `calib_cap--right--5/stButton#1`
- `calib_cap--right--5/stBaseButton-secondary#1`
- `calib_cap--right--5/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#21`
- `dashboard_left_column/stVerticalBlock#24`
- `calib_flip--right--5/stElementContainer#1`
- `calib_flip--right--5/stButton#1`
- `calib_flip--right--5/stBaseButton-primary#1`
- `calib_flip--right--5/stMarkdownContainer#1`
- `dashboard_left_column/stHorizontalBlock#8`
- `dashboard_left_column/stColumn#22`
- `dashboard_left_column/stVerticalBlock#25`
- `dashboard_left_column/stElementContainer#12`
- `dashboard_left_column/stMarkdownContainer#9`
- `dashboard_left_column/stColumn#23`
- `dashboard_left_column/stVerticalBlock#26`
- `calib_cap--right--6/stElementContainer#1`
- `calib_cap--right--6/stButton#1`
- `calib_cap--right--6/stBaseButton-secondary#1`
- `calib_cap--right--6/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#24`
- `dashboard_left_column/stVerticalBlock#27`
- `calib_flip--right--6/stElementContainer#1`
- `calib_flip--right--6/stButton#1`
- `calib_flip--right--6/stBaseButton-secondary#1`
- `calib_flip--right--6/stMarkdownContainer#1`
- `dashboard_left_column/stElementContainer#13`
- `dashboard_left_column/stMarkdownContainer#10`
- `dashboard_left_column/stElementContainer#14`
- `dashboard_left_column/stMarkdownContainer#11`
- `dashboard_left_column/stHorizontalBlock#9`
- `dashboard_left_column/stColumn#25`
- `dashboard_left_column/stVerticalBlock#28`
- `calib_gopen--right/stElementContainer#1`
- `calib_gopen--right/stButton#1`
- `calib_gopen--right/stBaseButton-secondary#1`
- `calib_gopen--right/stMarkdownContainer#1`
- `dashboard_left_column/stColumn#26`
- `dashboard_left_column/stVerticalBlock#29`
- `calib_gclosed--right/stElementContainer#1`
- `calib_gclosed--right/stButton#1`
- `calib_gclosed--right/stBaseButton-secondary#1`
- `calib_gclosed--right/stMarkdownContainer#1`
- `dashboard_left_column/stElementContainer#15`
- `dashboard_left_column/stCaptionContainer#5`
- `dashboard_left_column/stElementContainer#16`
- `dashboard_left_column/stCaptionContainer#6`
- `dashboard_left_column/stElementContainer#17`
- `dashboard_left_column/stMarkdownContainer#12`
- `calib_reset--right/stElementContainer#1`
- `calib_reset--right/stButton#1`
- `calib_reset--right/stBaseButton-secondary#1`
- `calib_reset--right/stMarkdownContainer#1`
- `dashboard_left_column/stElementContainer#18`
- `dashboard_left_column/stAlert#2`
- `dashboard_left_column/stAlertContainer#2`
- `dashboard_left_column/stMarkdownContainer#13`
- `calib_save--right/stElementContainer#1`
- `calib_save--right/stButton#1`
- `calib_save--right/stBaseButton-primary#1`
- `calib_save--right/stMarkdownContainer#1`
- `dashboard_left_column/stExpander#2`
- `dashboard_left_column/stMarkdownContainer#14`
- `dashboard_left_column/stVerticalBlock#30`
- `dashboard_left_column/stElementContainer#19`
- `dashboard_left_column/stCode#1`
- `dashboard_left_column/stElementContainer#20`
- `dashboard_left_column/stMarkdownContainer#15`
- `dashboard_left_column/stLayoutWrapper#14`
- `dashboard_left_column/stLayoutWrapper#15`
- `dashboard_left_column/stHorizontalBlock#10`
- `dashboard_left_column/stColumn#27`
- `dashboard_left_column/stVerticalBlock#31`
- `dashboard_left_column/stLayoutWrapper#16`
- `dashboard_left_column/stVerticalBlock#32`
- `dashboard_left_column/stLayoutWrapper#17`
- `dashboard_left_column/stHorizontalBlock#11`
- `dashboard_left_column/stElementContainer#21`
- `dashboard_left_column/stMarkdownContainer#16`
- `dashboard_left_column/stLayoutWrapper#18`
- `dashboard_left_column/stVerticalBlock#33`
- `dashboard_left_column/stLayoutWrapper#19`
- `dashboard_left_column/stHorizontalBlock#12`
- `dashboard_left_column/stColumn#28`
- `dashboard_left_column/stVerticalBlock#34`
- `dashboard_left_column/stElementContainer#22`
- `dashboard_left_column/stMarkdownContainer#17`
- `dashboard_left_column/stColumn#29`
- `dashboard_left_column/stVerticalBlock#35`
- `dashboard_left_column/stColumn#30`
- `dashboard_left_column/stVerticalBlock#36`
- `dashboard_left_column/stLayoutWrapper#20`
- `dashboard_left_column/stColumn#31`
- `dashboard_left_column/stVerticalBlock#37`
- `dashboard_left_column/stLayoutWrapper#21`
- `dashboard_left_column/stVerticalBlock#38`
- `dashboard_left_column/stLayoutWrapper#22`
- `dashboard_left_column/stHorizontalBlock#13`
- `dashboard_left_column/stElementContainer#23`
- `dashboard_left_column/stMarkdownContainer#18`
- `dashboard_left_column/stLayoutWrapper#23`
- `dashboard_left_column/stVerticalBlock#39`
- `dashboard_left_column/stElementContainer#24`
- `dashboard_left_column/stMarkdownContainer#19`
- `dashboard_left_column/stElementContainer#25`
- `dashboard_left_column/stMarkdownContainer#20`
- `dashboard_left_column/stLayoutWrapper#24`
- `dashboard_left_column/stVerticalBlock#40`
- `dashboard_left_column/stElementContainer#26`
- `dashboard_left_column/stAlert#3`
- `dashboard_left_column/stAlertContainer#3`
- `dashboard_left_column/stMarkdownContainer#21`
- `dashboard_left_column/stLayoutWrapper#25`
- `dashboard_left_column/stExpander#3`
- `dashboard_left_column/stMarkdownContainer#22`
- `dashboard_left_column/stVerticalBlock#41`
- `dashboard_left_column/stElementContainer#27`

## Keyed regions

| region | Streamlit (x,y w×h) | NiceGUI (x,y w×h) | Δx | Δy | Δw | Δh |
|---|---|---|---:|---:|---:|---:|
| `dashboard_outer_columns` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_outer_columns` | 80,56 1760×2202.8 | 80,56 1760×1261.3 | 0 | 0 | 0 | -941.5 |
| `dashboard_left_column` | 80,56 408×2202.8 | 80,56 408×1261.3 | 0 | 0 | 0 | -941.5 |
| `control_workspace` | 80,56 408×56 | 80,56 408×56 | 0 | 0 | 0 | 0 |
| `dashboard_left_column` | 80,166.4 408×104 | 80,166.4 408×162 | 0 | 0 | 0 | 58 |
| `dashboard_left_column` | 80,581.5 408×40 | 80,790.9 408×374.3 | 0 | 209.4 | 0 | 334.3 |
| `sidebar_platform_controls` | 80,1350.9 408×175.2 | 80,409.4 408×175.2 | 0 | -941.5 | 0 | 0 |
| `sidebar_platform_primary_row` | 80,1350.9 408×79.6 | 80,409.4 408×79.6 | 0 | -941.5 | 0 | 0 |
| `rig_status_card` | 80,1350.9 252.7×67.6 | 80,409.4 252.7×67.6 | 0 | -941.5 | 0 | 0 |
| `rig_status_card` | 97,1371.9 159.2×25.6 | 97,430.4 159.2×25.6 | 0 | -941.5 | 0 | 0 |
| `edit_rig_yaml` | 272.2,1364.7 43.5×40 | 272.2,423.2 43.5×40 | 0 | -941.5 | 0 | 0 |
| `platform_restart_card` | 417.5,1350.9 70.5×67.6 | 417.5,409.4 70.5×67.6 | 0 | -941.5 | 0 | 0 |
| `restart_platform_from_desktop` | 434.5,1364.7 36.5×40 | 434.5,423.2 36.5×40 | 0 | -941.5 | 0 | 0 |
| `cluster_status_bar` | 80,1446.5 408×67.6 | 80,505 408×67.6 | 0 | -941.5 | 0 | 0 |
| `cluster_status_bar` | 97,1467.5 16×25.6 | 97,526 16×25.6 | 0 | -941.5 | 0 | 0 |
| `training_host` | 129,1460.3 180×40 | 129,518.8 180×40 | 0 | -941.5 | 0 | 0 |
| `cluster_user` | 325,1460.3 300×40 | 325,518.8 300×40 | 0 | -941.5 | 0 | 0 |
| `cluster_connect` | 641,1460.3 74.8×40 | 641,518.8 74.8×40 | 0 | -941.5 | 0 | 0 |
| `session_service_controls` | 80,1542.1 408×174.4 | 80,600.5 408×174.4 | 0 | -941.6 | 0 | 0 |
| `session_service_controls` | 96,1558.1 376×25.6 | 96,616.5 376×25.6 | 0 | -941.6 | 0 | 0 |
| `session_service_controls` | 96,1660.5 376×40 | 96,718.9 376×40 | 0 | -941.6 | 0 | 0 |
| `stop_session_services` | 96,1660.5 180×40 | 96,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_session_services` | 292,1660.5 180×40 | 292,718.9 180×40 | 0 | -941.6 | 0 | 0 |
| `restart_follower_services` | 96,1830 37.7×40 | 96,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `arm_reconnect--right` | 181.5,1968.4 16×40 | 181.5,1026.9 16×40 | 0 | -941.5 | 0 | 0 |
| `factr_status_section` | 221.3,1732.5 125.3×276.8 | 221.3,790.9 125.3×276.8 | 0 | -941.6 | 0 | 0 |
| `factr_status_section` | 237.3,1748.5 93.3×121.6 | 237.3,806.9 93.3×121.6 | 0 | -941.6 | 0 | 0 |
| `factr_status_section` | 237.3,1748.5 93.3×65.6 | 237.3,806.9 93.3×65.6 | 0 | -941.6 | 0 | 0 |
| `restart_factr_services` | 237.3,1830 37.7×40 | 237.3,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `restart_camera_services` | 378.7,1830 37.7×40 | 378.7,888.5 37.7×40 | 0 | -941.5 | 0 | 0 |
| `dashboard_right_column` | 552,56 1288×2202.8 | 552,56 1288×1261.3 | 0 | 0 | 0 | -941.5 |
| `content_workspace` | 552,56 1288×56 | 552,56 1288×56 | 0 | 0 | 0 | 0 |
| `viewer_outer_columns` | 552,128 1288×2130.8 | 552,128 1288×1189.3 | 0 | 0 | 0 | -941.5 |
| `viewer_outer_columns` | 552,128 1288×960 | 552,128 1288×960 | 0 | 0 | 0 | 0 |
| `viser_outer_column` | 552,128 648.9×960 | 552,128 648.9×960 | 0 | 0 | 0 | 0 |
| `viser_outer_column` | 552,128 648.9×960 | 552,128 648.9×960 | 0 | 0 | 0 | 0 |
| `plotly_outer_column` | 1216.9,128 623.1×960 | 1216.9,128 623.1×960 | 0 | 0 | 0 | 0 |
| `plotly_outer_column` | 1216.9,128 623.1×960 | 1216.9,128 623.1×960 | 0 | 0 | 0 | 0 |
