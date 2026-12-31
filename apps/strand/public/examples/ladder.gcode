; Bridge ladder: strands between two walls that lean apart, 5 to 50 mm long.
; Print it once with each filament and write in the log how long they stay straight.
;PRINT material=PLA nozzle=0.4 temp=210
#<short>=5
#<long>=50
#<strands>=16
#<side>=4       ; mm between strands
#<tall>=6       ; the walls
#<v>=25         ; mm/s in the air
#<x0>=100
#<y0>=95
#<h>=0.2

M106 S0
#<layers>=ROUND[#<tall>/#<h>]
#<deepest>=[#<strands>+1]*#<side>
#<k>=1
WHILE [#<k> LE #<layers>+3] DO1
  ;LAYER
  #<z>=#<k>*#<h>
  ; two walls, 2.4 mm thick, printed as five lines each; the right one stands at an angle
  BEAD W0.48 H[#<h>]
  #<q>=0
  WHILE [#<q> LE 1] DO2
    #<j>=0
    WHILE [#<j> LE 4] DO3
      #<o>=#<j>*0.45
      IF [#<q> EQ 0] THEN #<xa>=#<x0>-#<o>, #<xb>=#<x0>-#<o>
      IF [#<q> EQ 1] THEN #<xa>=#<x0>+#<short>-3+#<o>, #<xb>=#<x0>+#<long>+3+#<o>
      #<ya>=#<y0>-#<side>
      #<yb>=#<y0>+#<deepest>-#<side>
      IF [#<j> MOD 2 EQ 1] THEN #<m>=#<xa>, #<xa>=#<xb>, #<xb>=#<m>, #<m>=#<ya>, #<ya>=#<yb>, #<yb>=#<m>
      IF [#<j> EQ 0] THEN
        G1 E-0.8 F1800
        G0 Z[#<z>+0.6] F1200
        G0 X[#<xa>] Y[#<ya>] F15000
        G0 Z[#<z>] F1200
        G1 E0.8 F1800
      ELSE
        G1 X[#<xa>] Y[#<ya>] E[BEAD] F3000
      ENDIF
      G1 X[#<xb>] Y[#<yb>] E[BEAD] F3000
      #<j>=#<j>+1
    END3
    #<q>=#<q>+1
  END2
  M106 S255
  ; the strands go on when the walls are up, then three layers of wall lock their ends in
  IF [#<k> EQ #<layers>] THEN
    BEAD D0.42
    #<i>=0
    WHILE [#<i> LT #<strands>] DO2
      #<y>=#<y0>+#<i>*#<side>
      #<right>=#<x0>+#<short>-3+[#<long>-#<short>+6]*[#<i>+1]*#<side>/#<deepest>+1.4
      G1 E-0.8 F1800
      G0 Z[#<z>+0.8] F1200
      G0 X[#<x0>-1.4] Y[#<y>] F9000
      G0 Z[#<z>+0.2] F1200
      G1 E0.8 F1800
      G1 X[#<right>] E[BEAD] F[#<v>*60]
      G4 P300
      #<i>=#<i>+1
    END2
  ENDIF
  #<k>=#<k>+1
END1
G1 E-0.8 F1800
G0 Z[#<tall>+8] F1200
