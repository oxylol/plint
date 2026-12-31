; Braid: three columns that wind over and under each other
;PRINT material=PLA nozzle=0.4
#<tall>=90
#<pitch>=90     ; height of one full plait
#<wide>=12      ; how far the columns swing sideways
#<thick>=6      ; and how far they swing front to back
#<rc>=4.3       ; radius of a column
#<h>=0.2
#<w>=0.45

#<layers>=ROUND[#<tall>/#<h>]
#<k>=1
M106 S0
WHILE [#<k> LE #<layers>] DO1
  ;LAYER
  #<z>=#<k>*#<h>
  #<c>=0
  WHILE [#<c> LT 3] DO2
    #<p>=360*#<z>/#<pitch>+#<c>*120
    #<cx>=128+#<wide>*SIN[#<p>]
    #<cy>=128+#<thick>*SIN[2*#<p>]
    #<j>=8                                                ; nine rings: solid
    G1 E-0.8 F1800
    G0 Z[#<z>+0.4] F1200
    G0 X[#<cx>+#<rc>-#<j>*#<w>] Y[#<cy>] F15000
    G0 Z[#<z>] F1200
    G1 E0.8 F1800
    BEAD W[#<w>] H[#<h>]
    WHILE [#<j> GE 0] DO3
      #<rr>=#<rc>-#<j>*#<w>
      G1 X[#<cx>+#<rr>] Y[#<cy>] E[BEAD] F3600
      G3 X[#<cx>+#<rr>] Y[#<cy>] I[-#<rr>] J0 E[BEAD] F3600
      #<j>=#<j>-1
    END3
    #<c>=#<c>+1
  END2
  ; a brim round the feet, in the first layer
  IF [#<k> EQ 1] THEN
    #<c>=0
    WHILE [#<c> LT 3] DO2
      #<p>=360*#<z>/#<pitch>+#<c>*120
      #<j>=1
      WHILE [#<j> LE 5] DO3
        #<rr>=#<rc>+#<j>*#<w>
        G0 X[128+#<wide>*SIN[#<p>]+#<rr>] Y[128+#<thick>*SIN[2*#<p>]] F9000
        G3 I[-#<rr>] J0 E[BEAD] F1500
        #<j>=#<j>+1
      END3
      #<c>=#<c>+1
    END2
  ENDIF
  M106 S255
  #<k>=#<k>+1
END1
G1 E-0.8 F1800
G0 Z[#<tall>+5] F1200
