; Grass: a thin plate with blades pulled straight up out of it
;PRINT material=PLA nozzle=0.4 temp=210
#<size>=42      ; the plate
#<gap>=4.6      ; blade to blade: closer, and the side of the nozzle bends the last one
#<blade>=3      ; height of a blade
#<h>=0.2
#<w>=0.5
#<x0>=128-#<size>/2
#<y0>=128-#<size>/2

; ---- the plate: three solid layers, lines crosswise
M106 S0
#<n>=ROUND[#<size>/#<w>]
#<k>=1
WHILE [#<k> LE 3] DO1
  ;LAYER
  BEAD W[#<size>/#<n>] H[#<h>]
  #<i>=0
  WHILE [#<i> LT #<n>] DO2
    #<c>=[#<i>+0.5]*#<size>/#<n>
    #<from>=0.25
    #<to>=#<size>-0.25
    IF [#<i> MOD 2 EQ 1] THEN #<from>=#<size>-0.25, #<to>=0.25
    IF [#<k> EQ 2] THEN
      IF [#<i> EQ 0] THEN
        G0 X[#<x0>+#<c>] Y[#<y0>+#<from>] F12000
        G0 Z[#<k>*#<h>] F1200
      ENDIF
      G1 X[#<x0>+#<c>] Y[#<y0>+#<from>] E[BEAD] F3000
      G1 Y[#<y0>+#<to>] E[BEAD] F3000
    ELSE
      IF [#<i> EQ 0] THEN
        G0 X[#<x0>+#<from>] Y[#<y0>+#<c>] F12000
        G0 Z[#<k>*#<h>] F1200
      ENDIF
      G1 X[#<x0>+#<from>] Y[#<y0>+#<c>] E[BEAD] F3000
      G1 X[#<x0>+#<to>] E[BEAD] F3000
    ENDIF
    #<i>=#<i>+1
  END2
  M106 S255
  #<k>=#<k>+1
END1

; ---- the blades: a drop to stand on, then a strand that gets thinner as it is pulled up
;LAYER
#<top>=3*#<h>
#<rows>=FIX[[#<size>-#<gap>]/#<gap>]
#<j>=0
WHILE [#<j> LE #<rows>] DO1
  #<i>=0
  WHILE [#<i> LE #<rows>] DO2
    #<col>=#<i>
    IF [#<j> MOD 2 EQ 1] THEN #<col>=#<rows>-#<i>
    #<x>=#<x0>+[#<size>-#<rows>*#<gap>]/2+#<col>*#<gap>
    #<y>=#<y0>+[#<size>-#<rows>*#<gap>]/2+#<j>*#<gap>
    G0 Z[#<top>+#<blade>+0.4] F1200
    G0 X[#<x>] Y[#<y>] F9000
    G0 Z[#<top>+0.15] F1200
    G1 E0.12 F60                                          ; the drop
    BEAD D0.5
    G1 Z[#<top>+#<blade>*0.4] E[BEAD] F240
    BEAD D0.35
    G1 Z[#<top>+#<blade>*0.8] E[BEAD] F240
    BEAD D0.25
    G1 Z[#<top>+#<blade>] E[BEAD] F240
    G4 P400
    #<i>=#<i>+1
  END2
  #<j>=#<j>+1
END1
G0 Z20 F1200
