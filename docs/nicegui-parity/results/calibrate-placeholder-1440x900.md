# calibrate-placeholder @ 1440x900

- layout nodes compared: **185**
- within 2px on x, y, width and height: **37**
- largest difference: **1388px**
- computed font, colour, background, opacity, padding, border and radius differences: **17**
- nodes only in Streamlit: **212**, only in NiceGUI: **0**

## Nodes off by more than 2px

| node | Streamlit (x,y w×h) | NiceGUI (x,y w×h) | Δx | Δy | Δw | Δh |
|---|---|---|---:|---:|---:|---:|
| `/stVerticalBlock#1` | 80,24 1280×2776.6 | 80,24 1280×1666.4 | 0 | 0 | 0 | -1110.2 |
| `/stLayoutWrapper#1` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stVerticalBlock#1` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stLayoutWrapper#1` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stHorizontalBlock#1` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stColumn#1` | 80,56 288×2744.6 | 80,56 288×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stVerticalBlock#2` | 80,56 288×2744.6 | 80,56 288×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stLayoutWrapper#2` | 80,56 288×2744.6 | 80,56 288×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_left_column/stVerticalBlock#1` | 80,56 288×2744.6 | 80,56 288×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_left_column/stElementContainer#1` | 80,166.4 288×152 | 80,166.4 288×187.6 | 0 | 0 | 0 | 35.6 |
| `dashboard_left_column/stAlert#1` | 80,166.4 288×152 | 80,1554.4 288×80 | 0 | 1388 | 0 | -72 |
| `dashboard_left_column/stAlertContainer#1` | 80,166.4 288×152 | 80,1554.4 288×80 | 0 | 1388 | 0 | -72 |
| `dashboard_left_column/stMarkdownContainer#1` | 124,182.4 228×136 | 80,370 288×65 | -44 | 187.6 | 60 | -71 |
| `dashboard_left_column/stLayoutWrapper#1` | 80,334.4 288×1129.8 | 80,435 288×175.2 | 0 | 100.6 | 0 | -954.6 |
| `dashboard_left_column/stVerticalBlock#2` | 80,334.4 288×1129.8 | 80,853.7 85.3×684.7 | 0 | 519.3 | -202.7 | -445.1 |
| `dashboard_left_column/stElementContainer#2` | 80,334.4 288×67.2 | 80,370 288×49 | 0 | 35.6 | 0 | -18.2 |
| `dashboard_left_column/stElementContainer#3` | 80,575.1 288×44.8 | 96,869.7 53.3×94.4 | 16 | 294.6 | -234.7 | 49.6 |
| `dashboard_left_column/stElementContainer#4` | 80,635.9 288×44.8 | 96,1036.1 32.9×486.3 | 16 | 400.2 | -255.1 | 441.5 |
| `dashboard_left_column/stLayoutWrapper#2` | 80,696.7 288×54.8 | 80,626.1 288×211.5 | 0 | -70.6 | 0 | 156.7 |
| `dashboard_left_column/stHorizontalBlock#1` | 80,696.7 288×54.8 | 80,853.7 288×684.7 | 0 | 157 | 0 | 629.9 |
| `dashboard_left_column/stColumn#1` | 80,696.7 85.3×54.8 | 80,853.7 85.3×684.7 | 0 | 157 | 0 | 629.9 |
| `dashboard_left_column/stVerticalBlock#3` | 80,696.7 85.3×54.8 | 80,853.7 85.3×684.7 | 0 | 157 | 0 | 629.9 |
| `dashboard_left_column/stColumn#2` | 181.3,696.7 85.3×54.8 | 96,1036.1 32.9×486.3 | -85.3 | 339.4 | -52.4 | 431.5 |
| `dashboard_left_column/stVerticalBlock#4` | 181.3,696.7 85.3×54.8 | 96,1036.1 53.3×486.3 | -85.3 | 339.4 | -32 | 431.5 |
| `dashboard_left_column/stColumn#3` | 282.7,696.7 85.3×54.8 | 144.9,1259.2 4.5×40 | -137.8 | 562.5 | -80.8 | -14.8 |
| `dashboard_left_column/stVerticalBlock#5` | 282.7,696.7 85.3×54.8 | 96,1036.1 32.9×486.3 | -186.7 | 339.4 | -52.4 | 431.5 |
| `dashboard_left_column/stLayoutWrapper#3` | 80,767.5 288×54.8 | 80,853.7 288×684.7 | 0 | 86.2 | 0 | 629.9 |
| `dashboard_left_column/stExpander#1` | 80,767.5 288×54.8 | 80,1650.4 288×40 | 0 | 882.9 | 0 | -14.8 |
| `dashboard_left_column/stMarkdownContainer#2` | 117,772.5 238×44.8 | 96,869.7 53.3×110.4 | -21 | 97.2 | -184.7 | 65.6 |
| `dashboard_left_column/stVerticalBlock#6` | 97,838.3 254×537.5 | 144.9,1259.2 16×40 | 47.9 | 420.9 | -238 | -497.5 |
| `dashboard_left_column/stElementContainer#5` | 97,838.3 254×67.2 | 298.7,869.7 53.3×94.4 | 201.7 | 31.4 | -200.7 | 27.2 |
| `dashboard_left_column/stLayoutWrapper#4` | 97,921.4 254×51.2 | 80,853.7 85.3×684.7 | -17 | -67.7 | -168.7 | 633.5 |
| `dashboard_left_column/stHorizontalBlock#2` | 97,921.4 254×51.2 | 96,869.7 53.3×150.4 | -1 | -51.7 | -200.7 | 99.2 |
| `dashboard_left_column/stColumn#4` | 97,921.4 141.7×51.2 | 181.3,853.7 85.3×684.7 | 84.3 | -67.7 | -56.4 | 633.5 |
| `dashboard_left_column/stVerticalBlock#7` | 97,921.4 141.7×51.2 | 181.3,853.7 85.3×684.7 | 84.3 | -67.7 | -56.4 | 633.5 |
| `dashboard_left_column/stElementContainer#6` | 97,921.4 141.7×51.2 | 298.7,1036.1 53.3×179.2 | 201.7 | 114.7 | -88.4 | 128 |
| `dashboard_left_column/stMarkdownContainer#3` | 97,921.4 141.7×67.2 | 96,1036.1 32.9×502.3 | -1 | 114.7 | -108.8 | 435.1 |
| `dashboard_left_column/stColumn#5` | 254.7,921.4 40.1×51.2 | 282.7,853.7 85.3×684.7 | 28 | -67.7 | 45.2 | 633.5 |
| `dashboard_left_column/stVerticalBlock#8` | 254.7,921.4 40.1×51.2 | 282.7,853.7 85.3×684.7 | 28 | -67.7 | 45.2 | 633.5 |
| `dashboard_left_column/stVerticalBlock#9` | 310.9,921.4 40.1×51.2 | 282.7,853.7 85.3×521.5 | -28.2 | -67.7 | 45.2 | 470.3 |
| `dashboard_left_column/stLayoutWrapper#5` | 97,988.6 254×51.2 | 96,869.7 53.3×150.4 | -1 | -118.9 | -200.7 | 99.2 |
| `dashboard_left_column/stHorizontalBlock#3` | 97,988.6 254×51.2 | 96,1036.1 53.3×486.3 | -1 | 47.5 | -200.7 | 435.1 |
| `dashboard_left_column/stVerticalBlock#10` | 97,988.6 141.7×51.2 | 298.7,1036.1 53.3×323.1 | 201.7 | 47.5 | -88.4 | 271.9 |
| `dashboard_left_column/stElementContainer#7` | 97,988.6 141.7×51.2 | 298.7,1231.2 53.3×128 | 201.7 | 242.6 | -88.4 | 76.8 |
| `dashboard_left_column/stMarkdownContainer#4` | 97,988.6 141.7×67.2 | 298.7,869.7 53.3×110.4 | 201.7 | -118.9 | -88.4 | 43.2 |
| `dashboard_left_column/stVerticalBlock#11` | 254.7,988.6 40.1×51.2 | 80,1554.4 288×80 | -174.7 | 565.8 | 247.9 | 28.8 |
| `dashboard_left_column/stVerticalBlock#12` | 310.9,988.6 40.1×51.2 | 97,1706.4 254×51.2 | -213.9 | 717.8 | 213.9 | 0 |
| `dashboard_left_column/stLayoutWrapper#6` | 97,1055.8 254×51.2 | 96,1036.1 53.3×486.3 | -1 | -19.7 | -200.7 | 435.1 |
| `dashboard_left_column/stHorizontalBlock#4` | 97,1055.8 254×51.2 | 298.7,869.7 53.3×150.4 | 201.7 | -186.1 | -200.7 | 99.2 |
| `dashboard_left_column/stElementContainer#8` | 97,1055.8 141.7×51.2 | 80,1554.4 288×80 | -17 | 498.6 | 146.3 | 28.8 |
| `dashboard_left_column/stMarkdownContainer#5` | 97,1055.8 141.7×67.2 | 298.7,1036.1 53.3×195.2 | 201.7 | -19.7 | -88.4 | 128 |
| `dashboard_left_column/stLayoutWrapper#7` | 97,1123 254×51.2 | 96,1036.1 53.3×486.3 | -1 | -86.9 | -200.7 | 435.1 |
| `dashboard_left_column/stElementContainer#9` | 97,1123 141.7×51.2 | 97,1706.4 254×51.2 | 0 | 583.4 | 112.3 | 0 |
| `dashboard_left_column/stMarkdownContainer#6` | 97,1123 141.7×67.2 | 298.7,1231.2 53.3×144 | 201.7 | 108.2 | -88.4 | 76.8 |
| `dashboard_left_column/stLayoutWrapper#8` | 97,1190.2 254×51.2 | 181.3,853.7 85.3×371.5 | 84.3 | -336.5 | -168.7 | 320.3 |
| `dashboard_left_column/stMarkdownContainer#7` | 97,1190.2 141.7×67.2 | 124,1570.4 228×64 | 27 | 380.2 | 86.3 | -3.2 |
| `dashboard_left_column/stLayoutWrapper#9` | 97,1257.4 254×51.2 | 282.7,853.7 85.3×521.5 | 185.7 | -403.7 | -168.7 | 470.3 |
| `dashboard_left_column/stMarkdownContainer#8` | 97,1257.4 141.7×67.2 | 117,1659.2 60.3×22.4 | 20 | 401.8 | -81.4 | -44.8 |
| `dashboard_left_column/stLayoutWrapper#10` | 97,1324.5 254×51.2 | 298.7,869.7 53.3×150.4 | 201.7 | -454.8 | -200.7 | 99.2 |
| `dashboard_left_column/stLayoutWrapper#11` | 80,970.4 288×40 | 298.7,1036.1 53.3×323.1 | 218.7 | 65.7 | -234.7 | 283.1 |
| `dashboard_left_column/stLayoutWrapper#12` | 80,1424.2 288×40 | 80,1554.4 288×80 | 0 | 130.2 | 0 | 40 |
| `dashboard_left_column/stLayoutWrapper#13` | 80,1545.2 288×175.2 | 80,1650.4 288×40 | 0 | 105.2 | 0 | -135.2 |
| `sidebar_platform_controls/stVerticalBlock#1` | 80,1545.2 288×175.2 | 80,435 288×175.2 | 0 | -1110.2 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#1` | 80,1545.2 288×79.6 | 80,435 288×79.6 | 0 | -1110.2 | 0 | 0 |
| `sidebar_platform_primary_row/stHorizontalBlock#1` | 80,1545.2 288×79.6 | 80,435 288×79.6 | 0 | -1110.2 | 0 | 0 |
| `sidebar_platform_primary_row/stLayoutWrapper#1` | 80,1545.2 252.7×79.6 | 80,435 252.7×79.6 | 0 | -1110.2 | 0 | 0 |
| `rig_status_card/stHorizontalBlock#1` | 80,1545.2 252.7×67.6 | 80,435 252.7×67.6 | 0 | -1110.2 | 0 | 0 |
| `rig_status_card/stElementContainer#1` | 97,1566.2 159.2×25.6 | 97,456 159.2×25.6 | 0 | -1110.2 | 0 | 0 |
| `rig_status_card/stMarkdownContainer#1` | 97,1566.2 159.2×41.6 | 97,456 159.2×41.6 | 0 | -1110.2 | 0 | 0 |
| `edit_rig_yaml/stElementContainer#1` | 272.2,1559 43.5×40 | 272.2,448.8 43.5×40 | 0 | -1110.2 | 0 | 0 |
| `edit_rig_yaml/stButton#1` | 272.2,1559 43.5×40 | 272.2,448.8 43.5×40 | 0 | -1110.2 | 0 | 0 |
| `edit_rig_yaml/stBaseButton-secondary#1` | 272.2,1559 43.5×40 | 272.2,448.8 43.5×40 | 0 | -1110.2 | 0 | 0 |
| `edit_rig_yaml/stMarkdownContainer#1` | 285.2,1567.8 17.5×22.4 | 285.2,457.5 17.5×22.4 | 0 | -1110.3 | 0 | 0 |
| `sidebar_platform_primary_row/stLayoutWrapper#2` | 348.7,1545.2 70.5×79.6 | 348.7,435 70.5×79.6 | 0 | -1110.2 | 0 | 0 |
| `platform_restart_card/stHorizontalBlock#1` | 348.7,1545.2 70.5×67.6 | 348.7,435 70.5×67.6 | 0 | -1110.2 | 0 | 0 |
| `restart_platform_from_desktop/stElementContainer#1` | 365.7,1559 36.5×40 | 365.7,448.8 36.5×40 | 0 | -1110.2 | 0 | 0 |
| `restart_platform_from_desktop/stButton#1` | 365.7,1559 36.5×40 | 365.7,448.8 36.5×40 | 0 | -1110.2 | 0 | 0 |
| `restart_platform_from_desktop/stBaseButton-secondary#1` | 365.7,1559 36.5×40 | 365.7,448.8 36.5×40 | 0 | -1110.2 | 0 | 0 |
| `restart_platform_from_desktop/stMarkdownContainer#1` | 377.7,1572 12.5×14 | 377.7,461.8 12.5×14 | 0 | -1110.2 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#2` | 80,1640.8 288×79.6 | 80,530.5 288×79.6 | 0 | -1110.3 | 0 | 0 |
| `sidebar_platform_controls/stVerticalBlock#2` | 80,1640.8 288×79.6 | 80,530.5 288×79.6 | 0 | -1110.3 | 0 | 0 |
| `sidebar_platform_controls/stLayoutWrapper#3` | 80,1640.8 288×79.6 | 80,530.5 288×79.6 | 0 | -1110.3 | 0 | 0 |
| `cluster_status_bar/stHorizontalBlock#1` | 80,1640.8 288×67.6 | 80,530.5 288×67.6 | 0 | -1110.3 | 0 | 0 |
| `cluster_status_bar/stElementContainer#1` | 97,1661.8 16×25.6 | 97,551.5 16×25.6 | 0 | -1110.3 | 0 | 0 |
| `cluster_status_bar/stMarkdownContainer#1` | 97,1661.8 16×41.6 | 97,551.5 16×41.6 | 0 | -1110.3 | 0 | 0 |
| `training_host/stElementContainer#1` | 129,1654.6 180×40 | 129,544.3 180×40 | 0 | -1110.3 | 0 | 0 |
| `training_host/stSelectbox#1` | 129,1654.6 180×40 | 129,544.3 180×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_user/stElementContainer#1` | 325,1654.6 254×40 | 325,544.3 254×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_user/stSelectbox#1` | 325,1654.6 254×40 | 325,544.3 254×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_connect/stElementContainer#1` | 595,1654.6 74.8×40 | 595,544.3 74.8×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_connect/stButton#1` | 595,1654.6 74.8×40 | 595,544.3 74.8×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_connect/stBaseButton-secondary#1` | 595,1654.6 74.8×40 | 595,544.3 74.8×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_connect/stMarkdownContainer#1` | 608,1663.4 48.8×22.4 | 608,553.1 48.8×22.4 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stVerticalBlock#1` | 80,1736.4 288×211.5 | 80,626.1 288×211.5 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stElementContainer#1` | 96,1752.4 256×25.6 | 96,642.1 256×25.6 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stMarkdownContainer#1` | 96,1752.4 256×41.6 | 96,642.1 256×41.6 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stElementContainer#2` | 96,1794 256×67.2 | 96,683.7 256×67.2 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stCaptionContainer#1` | 96,1794 256×83.2 | 96,683.7 256×83.2 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stLayoutWrapper#1` | 96,1877.2 256×54.8 | 96,766.9 256×54.8 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stHorizontalBlock#1` | 96,1877.2 256×54.8 | 96,766.9 256×54.8 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stColumn#1` | 96,1877.2 120×54.8 | 96,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stVerticalBlock#2` | 96,1877.2 120×54.8 | 96,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `stop_session_services/stElementContainer#1` | 96,1877.2 120×40 | 96,766.9 120×40 | 0 | -1110.3 | 0 | 0 |
| `stop_session_services/stButton#1` | 96,1877.2 120×40 | 96,766.9 120×40 | 0 | -1110.3 | 0 | 0 |
| `stop_session_services/stBaseButton-secondary#1` | 96,1877.2 120×40 | 96,766.9 120×40 | 0 | -1110.3 | 0 | 0 |
| `stop_session_services/stMarkdownContainer#1` | 113.9,1886 84.3×22.4 | 113.9,775.7 84.3×22.4 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stColumn#2` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls/stVerticalBlock#3` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `restart_session_services/stElementContainer#1` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `restart_session_services/stButton#1` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `restart_session_services/stBaseButton-secondary#1` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `restart_session_services/stMarkdownContainer#1` | 245,1882.2 94×44.8 | 245,771.9 94×44.8 | 0 | -1110.3 | 0 | 0 |
| `restart_follower_services/stElementContainer#1` | 96,2090.3 37.7×40 | 96,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_follower_services/stButton#1` | 96,2090.3 37.7×40 | 96,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_follower_services/stBaseButton-secondary#1` | 96,2090.3 37.7×40 | 96,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_follower_services/stMarkdownContainer#1` | 109,2099.1 11.7×22.4 | 109,988.9 11.7×22.4 | 0 | -1110.2 | 0 | 0 |
| `arm_reconnect--right/stElementContainer#1` | 144.9,2369.5 16×40 | 144.9,1259.2 16×40 | 0 | -1110.3 | 0 | 0 |
| `arm_reconnect--right/stButton#1` | 144.9,2369.5 16×40 | 144.9,1259.2 16×40 | 0 | -1110.3 | 0 | 0 |
| `arm_reconnect--right/stBaseButton-secondary#1` | 134.9,2369.5 26×40 | 134.9,1259.2 26×40 | 0 | -1110.3 | 0 | 0 |
| `arm_reconnect--right/stMarkdownContainer#1` | 147.9,2378.3 0×22.4 | 147.9,1268 0×22.4 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section/stVerticalBlock#1` | 181.3,1964 85.3×371.5 | 181.3,853.7 85.3×371.5 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#1` | 197.3,1980 53.3×150.4 | 197.3,869.7 53.3×150.4 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section/stHorizontalBlock#1` | 197.3,1980 53.3×150.4 | 197.3,869.7 53.3×150.4 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section/stElementContainer#1` | 197.3,1980 53.3×94.4 | 197.3,869.7 53.3×94.4 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#1` | 197.3,1980 53.3×110.4 | 197.3,869.7 53.3×110.4 | 0 | -1110.3 | 0 | 0 |
| `restart_factr_services/stElementContainer#1` | 197.3,2090.3 37.7×40 | 197.3,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_factr_services/stButton#1` | 197.3,2090.3 37.7×40 | 197.3,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_factr_services/stBaseButton-secondary#1` | 197.3,2090.3 37.7×40 | 197.3,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_factr_services/stMarkdownContainer#1` | 210.3,2099.1 11.7×22.4 | 210.3,988.9 11.7×22.4 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#2` | 197.3,2146.3 53.3×173.2 | 197.3,1036.1 53.3×173.2 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stVerticalBlock#2` | 197.3,2146.3 53.3×173.2 | 197.3,1036.1 53.3×173.2 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#3` | 197.3,2146.3 53.3×173.2 | 197.3,1036.1 53.3×173.2 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stHorizontalBlock#2` | 197.3,2146.3 53.3×173.2 | 197.3,1036.1 53.3×173.2 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stElementContainer#2` | 197.3,2146.3 53.3×102.4 | 197.3,1036.1 53.3×102.4 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#2` | 197.3,2146.3 53.3×118.4 | 197.3,1036.1 53.3×118.4 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stLayoutWrapper#4` | 197.3,2264.7 53.3×54.8 | 197.3,1154.5 53.3×54.8 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stPopover#1` | 197.3,2264.7 53.3×54.8 | 197.3,1154.5 53.3×54.8 | 0 | -1110.2 | 0 | 0 |
| `factr_status_section/stMarkdownContainer#3` | 210.3,2269.7 14.3×44.8 | 210.3,1159.5 14.3×44.8 | 0 | -1110.2 | 0 | 0 |
| `restart_camera_services/stElementContainer#1` | 298.7,2090.3 37.7×40 | 298.7,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_camera_services/stButton#1` | 298.7,2090.3 37.7×40 | 298.7,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_camera_services/stBaseButton-secondary#1` | 298.7,2090.3 37.7×40 | 298.7,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_camera_services/stMarkdownContainer#1` | 311.7,2099.1 11.7×22.4 | 311.7,988.9 11.7×22.4 | 0 | -1110.2 | 0 | 0 |
| `dashboard_outer_columns/stColumn#2` | 432,56 928×2744.6 | 432,56 928×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stVerticalBlock#3` | 432,56 928×2744.6 | 432,56 928×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns/stLayoutWrapper#3` | 432,56 928×2744.6 | 432,56 928×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_right_column/stVerticalBlock#1` | 432,56 928×2744.6 | 432,56 928×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_right_column/stLayoutWrapper#1` | 432,128 928×2672.6 | 432,128 928×1562.4 | 0 | 0 | 0 | -1110.2 |
| `viewer_outer_columns/stVerticalBlock#1` | 432,128 928×2672.6 | 432,128 928×1562.4 | 0 | 0 | 0 | -1110.2 |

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
| `dashboard_outer_columns` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_outer_columns` | 80,56 1280×2744.6 | 80,56 1280×1634.4 | 0 | 0 | 0 | -1110.2 |
| `dashboard_left_column` | 80,56 288×2744.6 | 80,56 288×1634.4 | 0 | 0 | 0 | -1110.2 |
| `control_workspace` | 80,56 288×56 | 80,56 288×56 | 0 | 0 | 0 | 0 |
| `dashboard_left_column` | 80,166.4 288×152 | 80,166.4 288×187.6 | 0 | 0 | 0 | 35.6 |
| `dashboard_left_column` | 80,696.7 288×54.8 | 80,853.7 288×684.7 | 0 | 157 | 0 | 629.9 |
| `sidebar_platform_controls` | 80,1545.2 288×175.2 | 80,435 288×175.2 | 0 | -1110.2 | 0 | 0 |
| `sidebar_platform_primary_row` | 80,1545.2 288×79.6 | 80,435 288×79.6 | 0 | -1110.2 | 0 | 0 |
| `rig_status_card` | 80,1545.2 252.7×67.6 | 80,435 252.7×67.6 | 0 | -1110.2 | 0 | 0 |
| `rig_status_card` | 97,1566.2 159.2×25.6 | 97,456 159.2×25.6 | 0 | -1110.2 | 0 | 0 |
| `edit_rig_yaml` | 272.2,1559 43.5×40 | 272.2,448.8 43.5×40 | 0 | -1110.2 | 0 | 0 |
| `platform_restart_card` | 348.7,1545.2 70.5×67.6 | 348.7,435 70.5×67.6 | 0 | -1110.2 | 0 | 0 |
| `restart_platform_from_desktop` | 365.7,1559 36.5×40 | 365.7,448.8 36.5×40 | 0 | -1110.2 | 0 | 0 |
| `cluster_status_bar` | 80,1640.8 288×67.6 | 80,530.5 288×67.6 | 0 | -1110.3 | 0 | 0 |
| `cluster_status_bar` | 97,1661.8 16×25.6 | 97,551.5 16×25.6 | 0 | -1110.3 | 0 | 0 |
| `training_host` | 129,1654.6 180×40 | 129,544.3 180×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_user` | 325,1654.6 254×40 | 325,544.3 254×40 | 0 | -1110.3 | 0 | 0 |
| `cluster_connect` | 595,1654.6 74.8×40 | 595,544.3 74.8×40 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls` | 80,1736.4 288×211.5 | 80,626.1 288×211.5 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls` | 96,1752.4 256×25.6 | 96,642.1 256×25.6 | 0 | -1110.3 | 0 | 0 |
| `session_service_controls` | 96,1877.2 256×54.8 | 96,766.9 256×54.8 | 0 | -1110.3 | 0 | 0 |
| `stop_session_services` | 96,1877.2 120×40 | 96,766.9 120×40 | 0 | -1110.3 | 0 | 0 |
| `restart_session_services` | 232,1877.2 120×54.8 | 232,766.9 120×54.8 | 0 | -1110.3 | 0 | 0 |
| `restart_follower_services` | 96,2090.3 37.7×40 | 96,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `arm_reconnect--right` | 144.9,2369.5 16×40 | 144.9,1259.2 16×40 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section` | 181.3,1964 85.3×371.5 | 181.3,853.7 85.3×371.5 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section` | 197.3,1980 53.3×150.4 | 197.3,869.7 53.3×150.4 | 0 | -1110.3 | 0 | 0 |
| `factr_status_section` | 197.3,1980 53.3×94.4 | 197.3,869.7 53.3×94.4 | 0 | -1110.3 | 0 | 0 |
| `restart_factr_services` | 197.3,2090.3 37.7×40 | 197.3,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `restart_camera_services` | 298.7,2090.3 37.7×40 | 298.7,980.1 37.7×40 | 0 | -1110.2 | 0 | 0 |
| `dashboard_right_column` | 432,56 928×2744.6 | 432,56 928×1634.4 | 0 | 0 | 0 | -1110.2 |
| `content_workspace` | 432,56 928×56 | 432,56 928×56 | 0 | 0 | 0 | 0 |
| `viewer_outer_columns` | 432,128 928×2672.6 | 432,128 928×1562.4 | 0 | 0 | 0 | -1110.2 |
| `viewer_outer_columns` | 432,128 928×780 | 432,128 928×780 | 0 | 0 | 0 | 0 |
| `viser_outer_column` | 432,128 465.3×780 | 432,128 465.3×780 | 0 | 0 | 0 | 0 |
| `viser_outer_column` | 432,128 465.3×780 | 432,128 465.3×780 | 0 | 0 | 0 | 0 |
| `plotly_outer_column` | 913.3,128 446.7×780 | 913.3,128 446.7×780 | 0 | 0 | 0 | 0 |
| `plotly_outer_column` | 913.3,128 446.7×780 | 913.3,128 446.7×780 | 0 | 0 | 0 | 0 |
