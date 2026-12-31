; Drop in water: a round plate whose layers bend, little by little, into rings. Curved layers, no steps on top
;PRINT material=PLA nozzle=0.4
#<r>=38
#<amp>=0.9      ; the rings go this far up and down
#<len>=16       ; mm from crest to crest
#<layers>=16
#<h>=0.2        ; middle height of a layer
#<w>=0.46

M106 S0
#<rings>=ROUND[#<r>/#<w>]
#<pitch>=#<r>/#<rings>
#<k>=1
WHILE [#<k> LE #<layers>] DO1
  ;LAYER
  ; how much of the wave this layer has, and the one below it: none on the bed, all of it on top
  #<now>=[#<k>-1]/[#<layers>-1]
  #<was>=MAX[0,[#<k>-2]/[#<layers>-1]]
  #<a>=60
  #<first>=1
  WHILE [#<a> LE #<rings>*360] DO2
    #<t>=#<a>
    IF [#<k> MOD 2 EQ 0] THEN #<t>=#<rings>*360-#<a>+60  ; every other layer from the rim inwards
    #<rr>=#<pitch>*#<t>/360
    #<wave>=#<amp>*COS[360*#<rr>/#<len>]
    #<z>=#<k>*#<h>+#<now>*#<wave>
    #<gap>=#<h>+[#<now>-#<was>]*#<wave>                   ; the layer is thicker on the crests
    BEAD W[#<pitch>] H[MAX[0.06,#<gap>]]
    IF [#<first> EQ 1] THEN
      G1 E-0.8 F1800
      G0 Z[#<k>*#<h>+3] F1200
      G0 X[128+#<rr>*COS[#<t>]] Y[128+#<rr>*SIN[#<t>]] F12000
      G0 Z[#<z>] F1200
      G1 E0.8 F1800
      #<first>=0
    ELSE
      G1 X[128+#<rr>*COS[#<t>]] Y[128+#<rr>*SIN[#<t>]] Z[#<z>] E[BEAD] F2400
    ENDIF
    #<a>=#<a>+MIN[30,57.3/MAX[1,#<rr>]]                   ; about 1 mm a move
  END2
  M106 S255
  #<k>=#<k>+1
END1
G1 E-0.8 F1800
G0 Z20 F1200
