; Wire cone: rings held up by strands that stand in the air
;PRINT material=PLA nozzle=0.4 temp=205
#<r0>=28        ; radius at the foot
#<r1>=16        ; radius at the top
#<storeys>=5
#<rise>=3.4     ; a storey: the nozzle sticks out only 4.2 mm below the head
#<feet>=12
#<d>=0.6        ; the strand is round
#<air>=180      ; F in the air: 3 mm/s

; ---- the foot: three rings side by side, three layers
M106 S0
#<k>=1
WHILE [#<k> LE 3] DO1
  ;LAYER
  #<j>=1
  WHILE [#<j> LE 3] DO2
    #<rr>=#<r0>+[#<j>-2]*0.6
    G0 X[128+#<rr>] Y128 F12000
    G0 Z[#<k>*0.2] F1200
    BEAD W0.64 H0.2
    G3 X[128+#<rr>] Y128 I[-#<rr>] J0 E[BEAD] F1800
    #<j>=#<j>+1
  END2
  M106 S255
  #<k>=#<k>+1
END1
#<z>=0.6

; ---- the storeys
BEAD D[#<d>]
#<s>=0
#<turn>=0
WHILE [#<s> LT #<storeys>] DO1
  ;LAYER
  #<ra>=#<r0>+[#<r1>-#<r0>]*#<s>/#<storeys>
  #<rb>=#<r0>+[#<r1>-#<r0>]*[#<s>+1]/#<storeys>
  #<top>=#<z>+#<rise>
  G1 E-0.8 F1800
  G0 Z[#<top>+0.6] F1200
  G0 X[128+#<ra>*COS[#<turn>]] Y[128+#<ra>*SIN[#<turn>]] F6000
  G0 Z[#<z>+0.27] F1200                                   ; the nozzle's height is the top of the strand
  G1 E0.8 F1800
  #<i>=0
  WHILE [#<i> LT #<feet>] DO2
    #<a>=#<turn>+#<i>*360/#<feet>
    G1 X[128+#<rb>*COS[#<a>]] Y[128+#<rb>*SIN[#<a>]] Z[#<top>] E[BEAD] F[#<air>]
    G4 P800                                               ; let it set
    IF [#<i> LT #<feet>-1] THEN
      G1 X[128+#<rb>*COS[#<a>+5]] Y[128+#<rb>*SIN[#<a>+5]] E[BEAD] F[#<air>]
      #<b>=#<a>+360/#<feet>
      G1 X[128+#<ra>*COS[#<b>]] Y[128+#<ra>*SIN[#<b>]] Z[#<z>+0.27] E[BEAD] F[#<air>*1.4]
      G4 P300
    ENDIF
    #<i>=#<i>+1
  END2
  ; the ring that ties the tops together, a wait at each of them
  ;LAYER
  G1 E-0.8 F1800
  G0 Z[#<top>+0.9] F1200
  G0 X[128+#<rb>*COS[#<turn>]] Y[128+#<rb>*SIN[#<turn>]] F6000
  G0 Z[#<top>+0.36] F1200
  G1 E0.8 F1800
  #<i>=1
  WHILE [#<i> LE #<feet>*6] DO2
    #<a>=#<turn>+#<i>*60/#<feet>
    G1 X[128+#<rb>*COS[#<a>]] Y[128+#<rb>*SIN[#<a>]] E[BEAD] F[#<air>*1.6]
    IF [#<i> MOD 6 EQ 0] THEN
      G4 P200
    ENDIF
    #<i>=#<i>+1
  END2
  #<z>=#<top>+0.36
  #<turn>=#<turn>+180/#<feet>                             ; the next feet stand between these
  #<s>=#<s>+1
END1
G1 E-0.8 F1800
G0 Z[#<z>+5] F1200
