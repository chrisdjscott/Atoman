
"""
Settings for filters.

Dialogs must be named like: FilterNameSettingsDialog
    where FilterName is the (capitalised) name of the
    filter with no spaces. Eg "Point defects" becomes
    "PointDefectsSettingsDialog".

@author: Chris Scott

"""
import sys
import logging
import functools

import numpy as np
from PySide import QtGui, QtCore

from ..visutils.utilities import iconPath
from . import genericForm
from ..rendering import slicePlane
from ..state.atoms import elements
try:
    from .. import resources
except ImportError:
    print "ERROR: could not import resources: ensure setup.py ran correctly"
    sys.exit(36)


################################################################################
class GenericSettingsDialog(QtGui.QDialog):
    def __init__(self, title, parent):
        super(GenericSettingsDialog, self).__init__(parent)
        
        self.setWindowFlags(self.windowFlags() | QtCore.Qt.WindowStaysOnTopHint)
        
        self.parent = parent
        self.mainWindow = self.parent.mainWindow
        self.pipelinePage = self.parent.filterTab
        
        self.logger = logging.getLogger(__name__)
        
        # get tab and filter id's
        array = title.split("(")[1].split(")")[0].split()
        self.listID = int(array[1])
        self.filterID = int(array[3])
        
        self.setModal(0)
        self.setSizePolicy(QtGui.QSizePolicy.Minimum, QtGui.QSizePolicy.Minimum)
        
        self.setWindowTitle(title)
        self.setWindowIcon(QtGui.QIcon(iconPath("preferences-system.svg")))
#        self.resize(500,300)
        
        dialogLayout = QtGui.QVBoxLayout()
        dialogLayout.setAlignment(QtCore.Qt.AlignTop)
#        dialogLayout.setContentsMargins(0, 0, 0, 0)
#        dialogLayout.setSpacing(0)
        
        tabWidget = QtGui.QTabWidget()
        
        # filter settings
        self.contentLayout = QtGui.QVBoxLayout()
        self.contentLayout.setAlignment(QtCore.Qt.AlignTop)
        self.contentLayout.setContentsMargins(0, 0, 0, 0)
        self.contentLayout.setSpacing(0)
        
        contentWidget = QtGui.QWidget() #QtGui.QGroupBox(title)
#        contentWidget.setAlignment(QtCore.Qt.AlignCenter)
        contentWidget.setLayout(self.contentLayout)
        
#        dialogLayout.addWidget(contentWidget)
        tabWidget.addTab(contentWidget, "Calculate")
        
        # display settings
        self.displaySettingsLayout = QtGui.QVBoxLayout()
        self.displaySettingsLayout.setAlignment(QtCore.Qt.AlignTop)
        self.displaySettingsLayout.setContentsMargins(0, 0, 0, 0)
        self.displaySettingsLayout.setSpacing(0)
        
        displaySettingsWidget = QtGui.QWidget()
        displaySettingsWidget.setLayout(self.displaySettingsLayout)
        
        tabWidget.addTab(displaySettingsWidget, "Display")
        
        dialogLayout.addWidget(tabWidget)
        self.setLayout(dialogLayout)
        
        # buttons
        closeButton = QtGui.QPushButton("Hide")
        closeButton.setAutoDefault(1)
        self.connect(closeButton, QtCore.SIGNAL('clicked()'), self.close)
        
        buttonWidget = QtGui.QWidget()
        buttonLayout = QtGui.QHBoxLayout(buttonWidget)
        buttonLayout.setAlignment(QtCore.Qt.AlignCenter)
#        buttonLayout.addStretch()
        buttonLayout.addWidget(closeButton)
        
        dialogLayout.addWidget(buttonWidget)
        
        # filtering enabled by default
        self.filteringEnabled = True
        
        # help page
        self.helpPage = None
    
    def addLinkToHelpPage(self, page):
        """
        Add button with link to help page
        
        """
        helpButton = QtGui.QPushButton(QtGui.QIcon(iconPath("Help-icon.png")), "Show help")
        helpButton.setToolTip("Show help page")
        helpButton.setAutoDefault(0)
        helpButton.clicked.connect(self.loadHelpPage)
        self.newRow()
        self.newRow().addWidget(helpButton)
        self.helpPage = page
    
    def loadHelpPage(self):
        """
        Load the help page
        
        """
        if self.helpPage is None:
            return
        
        self.mainWindow.helpWindow.loadPage(self.helpPage)
        self.mainWindow.showHelp()
    
    def addFilteringGroupBox(self, title="Enable filtering", slot=None, checked=False):
        """
        Add a group box that contains filtering options
        
        """
        # widget
        grp = QtGui.QGroupBox(title)
        grp.setCheckable(True)
        
        # layout
        grpLayout = QtGui.QVBoxLayout()
        grpLayout.setAlignment(QtCore.Qt.AlignTop)
        grpLayout.setContentsMargins(0,0,0,0)
        grpLayout.setSpacing(0)
        grp.setLayout(grpLayout)
        
        # connect toggled signal
        if slot is not None:
            grp.toggled.connect(slot)
        
        # initial check status
        grp.setChecked(checked)
        
        # add to form layout
        row = self.newRow()
        row.addWidget(grp)
        
        return grpLayout
    
    def addEnableFilteringCheck(self):
        """
        Add the enable filtering check to the form
        
        """
        self.enableFilteringCheck = QtGui.QCheckBox("Enable filtering")
        self.enableFilteringCheck.stateChanged.connect(self.enableFilteringChanged)
        self.enableFilteringCheck.setCheckState(QtCore.Qt.Unchecked)
        self.filteringEnabled = False
        row = self.newRow()
        row.addWidget(self.enableFilteringCheck)
        row = self.newRow()
    
    def enableFilteringChanged(self, checkState):
        """
        Enable filtering option has changed
        
        """
        if checkState == QtCore.Qt.Unchecked:
            self.filteringEnabled = False
        else:
            self.filteringEnabled = True
        
        self.logger.debug("Enable filtering changed (%s): %r", self.filterType, self.filteringEnabled)
    
    def newRow(self, align=None):
        """
        New filter settings row.
        
        """
        row = genericForm.FormRow(align=align)
        self.contentLayout.addWidget(row)
        
        return row
    
    def removeRow(self,row):
        """
        Remove filter settings row
        
        """
        self.contentLayout.removeWidget(row)  
    
    def newDisplayRow(self, align=None):
        """
        New display settings row.
        
        """
        row = genericForm.FormRow(align=align)
        self.displaySettingsLayout.addWidget(row)
        
        return row
    
    def closeEvent(self, event):
        self.hide()
    
    def refresh(self):
        """
        Called whenever a new input is loaded.
        
        Should be overridden if required.
        
        """
        pass


################################################################################
class SpecieSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(SpecieSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Specie"
        
        # specie list
        self.specieList = QtGui.QListWidget(self)
#         self.specieList.setFixedHeight(100)
        self.specieList.setFixedWidth(200)
        row = self.newRow()
        row.addWidget(self.specieList)
        
        self.refresh()
    
    def getVisibleSpecieList(self):
        """
        Return list of visible species
        
        """
        visibleSpecieList = []
        for i in xrange(self.specieList.count()):
            item = self.specieList.item(i)
            if item.checkState() == QtCore.Qt.Checked:
                visibleSpecieList.append(item.symbol)
        
        return visibleSpecieList
    
    def refresh(self):
        """
        Refresh the specie list
        
        """
        self.logger.debug("Refreshing specie filter options")
        
        inputSpecieList = self.pipelinePage.inputState.specieList
        refSpecieList = self.pipelinePage.refState.specieList
        
        # set of added species
        currentSpecies = set()
        
        # remove species that don't exist
        num = self.specieList.count()
        for i in xrange(num - 1, -1, -1):
            item = self.specieList.item(i)
            
            # remove if doesn't exist in both ref and input
            if item.symbol not in inputSpecieList and item.symbol not in refSpecieList:
                self.logger.debug("  Removing specie option: %s", item.symbol)
                self.specieList.takeItem(i) # does this delete it?
            
            else:
                currentSpecies.add(item.symbol)
        
        # unique species from ref/input
        combinedSpecieList = list(inputSpecieList) + list(refSpecieList)
        uniqueCurrentSpecies = set(combinedSpecieList)
        
        # add species that aren't already added
        for sym in uniqueCurrentSpecies:
            if sym in currentSpecies:
                self.logger.debug("  Keeping specie option: %s", sym)
            
            else:
                self.logger.debug("  Adding specie option: %s", sym)
                name = elements.atomName(sym)
                item = SpecieListItem(sym, name=name)
                self.specieList.addItem(item)

################################################################################

class CropBoxSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(CropBoxSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Crop box"
        
        self.xmin = 0.0
        self.xmax = 0.0
        self.ymin = 0.0
        self.ymax = 0.0
        self.zmin = 0.0
        self.zmax = 0.0
        self.xEnabled = 0
        self.yEnabled = 0
        self.zEnabled = 0
        self.invertSelection = 0
        
        label = QtGui.QLabel( " X Min " )
        label2 = QtGui.QLabel( " X Max " )
        self.xCropCheckBox = QtGui.QCheckBox(" X Crop Enabled")
        self.xCropCheckBox.setChecked(0)
        self.connect( self.xCropCheckBox, QtCore.SIGNAL('stateChanged(int)'), self.changedXEnabled )
        self.xMinRangeSpinBox = QtGui.QDoubleSpinBox()
        self.xMinRangeSpinBox.setSingleStep(0.1)
        self.xMinRangeSpinBox.setMinimum(-9999.0)
        self.xMinRangeSpinBox.setMaximum(9999.0)
        self.xMinRangeSpinBox.setValue(self.xmin)
        self.connect(self.xMinRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setXMin)
        self.xMaxRangeSpinBox = QtGui.QDoubleSpinBox()
        self.xMaxRangeSpinBox.setSingleStep(0.1)
        self.xMaxRangeSpinBox.setMinimum(-9999.0)
        self.xMaxRangeSpinBox.setMaximum(9999.0)
        self.xMaxRangeSpinBox.setValue(self.xmax)
        self.connect(self.xMaxRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setXMax)
        row = self.newRow()
        row.addWidget( self.xCropCheckBox )
        row = self.newRow()
        row.addWidget( label )
        row.addWidget( self.xMinRangeSpinBox )
        row.addWidget( label2 )
        row.addWidget( self.xMaxRangeSpinBox )
        
        self.newRow()
        
        label = QtGui.QLabel( " Y Min " )
        label2 = QtGui.QLabel( " Y Max " )
        self.yCropCheckBox = QtGui.QCheckBox(" Y Crop Enabled")
        self.yCropCheckBox.setChecked(0)
        self.connect( self.yCropCheckBox, QtCore.SIGNAL('stateChanged(int)'), self.changedYEnabled )
        self.yMinRangeSpinBox = QtGui.QDoubleSpinBox()
        self.yMinRangeSpinBox.setSingleStep(0.1)
        self.yMinRangeSpinBox.setMinimum(-9999.0)
        self.yMinRangeSpinBox.setMaximum(9999.0)
        self.yMinRangeSpinBox.setValue(self.ymin)
        self.connect(self.yMinRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setYMin)
        self.yMaxRangeSpinBox = QtGui.QDoubleSpinBox()
        self.yMaxRangeSpinBox.setSingleStep(0.1)
        self.yMaxRangeSpinBox.setMinimum(-9999.0)
        self.yMaxRangeSpinBox.setMaximum(9999.0)
        self.yMaxRangeSpinBox.setValue(self.ymax)
        self.connect(self.yMaxRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setYMax)
        row = self.newRow()
        row.addWidget( self.yCropCheckBox )
        row = self.newRow()
        row.addWidget( label )
        row.addWidget( self.yMinRangeSpinBox )
        row.addWidget( label2 )
        row.addWidget( self.yMaxRangeSpinBox )
        
        self.newRow()
        
        label = QtGui.QLabel( " Z Min " )
        label2 = QtGui.QLabel( " Z Max " )
        self.zCropCheckBox = QtGui.QCheckBox(" Z Crop Enabled")
        self.zCropCheckBox.setChecked(0)
        self.connect( self.zCropCheckBox, QtCore.SIGNAL('stateChanged(int)'), self.changedZEnabled )
        self.zMinRangeSpinBox = QtGui.QDoubleSpinBox()
        self.zMinRangeSpinBox.setSingleStep(0.1)
        self.zMinRangeSpinBox.setMinimum(-9999.0)
        self.zMinRangeSpinBox.setMaximum(9999.0)
        self.zMinRangeSpinBox.setValue(self.zmin)
        self.connect(self.zMinRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setZMin)
        self.zMaxRangeSpinBox = QtGui.QDoubleSpinBox()
        self.zMaxRangeSpinBox.setSingleStep(0.1)
        self.zMaxRangeSpinBox.setMinimum(-9999.0)
        self.zMaxRangeSpinBox.setMaximum( 9999.0)
        self.zMaxRangeSpinBox.setValue(self.zmax)
        self.connect(self.zMaxRangeSpinBox, QtCore.SIGNAL('valueChanged(double)'), self.setZMax)
        row = self.newRow()
        row.addWidget( self.zCropCheckBox )
        row = self.newRow()
        row.addWidget( label )
        row.addWidget( self.zMinRangeSpinBox )
        row.addWidget( label2 )
        row.addWidget( self.zMaxRangeSpinBox )
        
        self.newRow()
        
        self.setToLatticeButton = QtGui.QPushButton('Set to lattice')
        self.setToLatticeButton.setAutoDefault(0)
        self.setToLatticeButton.setStatusTip('Set crop to lattice dimensions')
        self.connect(self.setToLatticeButton, QtCore.SIGNAL('clicked()'), self.setCropToLattice)
        row = self.newRow(align='Center')
        row.addWidget(self.setToLatticeButton)
        
        # invert selection
        self.invertCheckBox = QtGui.QCheckBox("Invert selection")
        self.invertCheckBox.setChecked(0)
        self.invertCheckBox.stateChanged.connect(self.invertChanged)
        
        row = self.newRow()
        row.addWidget(self.invertCheckBox)
    
    def invertChanged(self, index):
        """
        Invert setting changed.
        
        """
        if self.invertCheckBox.isChecked():
            self.invertSelection = 1
        
        else:
            self.invertSelection = 0
    
    def setCropToLattice( self ):
        self.xMinRangeSpinBox.setValue( 0.0 )
        self.xMaxRangeSpinBox.setValue( self.pipelinePage.inputState.cellDims[0] )
        self.yMinRangeSpinBox.setValue( 0.0 )
        self.yMaxRangeSpinBox.setValue( self.pipelinePage.inputState.cellDims[1] )
        self.zMinRangeSpinBox.setValue( 0.0 )
        self.zMaxRangeSpinBox.setValue( self.pipelinePage.inputState.cellDims[2] )
    
    def changedXEnabled( self ):
        if self.xCropCheckBox.isChecked():
            self.xEnabled = 1
        else:
            self.xEnabled = 0
    
    def changedYEnabled( self ):
        if self.yCropCheckBox.isChecked():
            self.yEnabled = 1
        else:
            self.yEnabled = 0
    
    def changedZEnabled( self ):
        if self.zCropCheckBox.isChecked():
            self.zEnabled = 1
        else:
            self.zEnabled = 0
    
    def setXMin( self, val ):
        self.xmin = val
    
    def setXMax( self, val ):
        self.xmax = val
    
    def setYMin( self, val ):
        self.ymin = val
    
    def setYMax( self, val ):
        self.ymax = val
    
    def setZMin( self, val ):
        self.zmin = val
    
    def setZMax( self, val ):
        self.zmax = val
    
    def refresh(self):
        self.xMinRangeSpinBox.setValue(self.xmin)
        self.xMaxRangeSpinBox.setValue(self.xmax)
        self.yMinRangeSpinBox.setValue(self.ymin)
        self.yMaxRangeSpinBox.setValue(self.ymax)
        self.zMinRangeSpinBox.setValue(self.zmin)
        self.zMaxRangeSpinBox.setValue(self.zmax)
        self.xCropCheckBox.setChecked( self.xEnabled )
        self.yCropCheckBox.setChecked( self.yEnabled )
        self.zCropCheckBox.setChecked( self.zEnabled )
    
    def reset(self):
        self.xmin = 0.0
        self.xmax = 0.0
        self.ymin = 0.0
        self.ymax = 0.0
        self.zmin = 0.0
        self.zmax = 0.0
        self.xEnabled = 0
        self.yEnabled = 0
        self.zEnabled = 0
        self.refresh()


################################################################################
class CropSphereSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(CropSphereSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Crop sphere"
        
        self.xCentre = 0.0
        self.yCentre = 0.0
        self.zCentre = 0.0
        self.radius = 1.0
        self.invertSelection = 0
        
        self.xCentreSpinBox = QtGui.QDoubleSpinBox()
        self.xCentreSpinBox.setSingleStep(0.01)
        self.xCentreSpinBox.setMinimum(-9999.0)
        self.xCentreSpinBox.setMaximum( 9999.0)
        self.xCentreSpinBox.setValue(self.xCentre)
        self.xCentreSpinBox.valueChanged.connect(self.xCentreChanged)
        
        self.yCentreSpinBox = QtGui.QDoubleSpinBox()
        self.yCentreSpinBox.setSingleStep(0.01)
        self.yCentreSpinBox.setMinimum(-9999.0)
        self.yCentreSpinBox.setMaximum( 9999.0)
        self.yCentreSpinBox.setValue(self.yCentre)
        self.yCentreSpinBox.valueChanged.connect(self.yCentreChanged)
        
        self.zCentreSpinBox = QtGui.QDoubleSpinBox()
        self.zCentreSpinBox.setSingleStep(0.01)
        self.zCentreSpinBox.setMinimum(-9999.0)
        self.zCentreSpinBox.setMaximum( 9999.0)
        self.zCentreSpinBox.setValue(self.zCentre)
        self.zCentreSpinBox.valueChanged.connect(self.zCentreChanged)
        
        label = QtGui.QLabel("Centre: ")
        comma = QtGui.QLabel(" , ")
        comma2 = QtGui.QLabel(" , ")
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.xCentreSpinBox)
        row.addWidget(comma)
        row.addWidget(self.yCentreSpinBox)
        row.addWidget(comma2)
        row.addWidget(self.zCentreSpinBox)
        
        # set to centre
        self.setToLatticeButton = QtGui.QPushButton('Set to lattice centre')
        self.setToLatticeButton.setAutoDefault(0)
        self.setToLatticeButton.setStatusTip('Set to lattice centre')
        self.setToLatticeButton.clicked.connect(self.setToLattice)
        row = self.newRow(align='Center')
        row.addWidget(self.setToLatticeButton)
        
        # radius
        self.radiusSpinBox = QtGui.QDoubleSpinBox()
        self.radiusSpinBox.setSingleStep(0.01)
        self.radiusSpinBox.setMinimum(0.0)
        self.radiusSpinBox.setMaximum(9999.0)
        self.radiusSpinBox.setValue(self.radius)
        self.radiusSpinBox.valueChanged.connect(self.radiusChanged)
        
        label = QtGui.QLabel("Radius: ")
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.radiusSpinBox)
        
        # invert selection
        self.invertCheckBox = QtGui.QCheckBox("Invert selection")
        self.invertCheckBox.setChecked(0)
        self.invertCheckBox.stateChanged.connect(self.invertChanged)
        
        row = self.newRow()
        row.addWidget(self.invertCheckBox)
    
    def invertChanged(self, index):
        """
        Invert setting changed.
        
        """
        if self.invertCheckBox.isChecked():
            self.invertSelection = 1
        
        else:
            self.invertSelection = 0
    
    def setToLattice(self):
        """
        Set centre to lattice centre.
        
        """
        self.xCentreSpinBox.setValue(self.pipelinePage.inputState.cellDims[0] / 2.0)
        self.yCentreSpinBox.setValue(self.pipelinePage.inputState.cellDims[1] / 2.0)
        self.zCentreSpinBox.setValue(self.pipelinePage.inputState.cellDims[2] / 2.0)
    
    def radiusChanged(self, val):
        """
        Radius changed.
        
        """
        self.radius = val
    
    def xCentreChanged(self, val):
        """
        X centre changed.
        
        """
        self.xCentre = val
    
    def yCentreChanged(self, val):
        """
        Y centre changed.
        
        """
        self.yCentre = val
    
    def zCentreChanged(self, val):
        """
        Z centre changed.
        
        """
        self.zCentre = val
        
################################################################################

class SpecieListItem(QtGui.QListWidgetItem):
    """
    Item in a specie list widget.
    
    """
    def __init__(self, symbol, name=None):
        super(SpecieListItem, self).__init__()
        
        # add check box
        self.setFlags(self.flags() | QtCore.Qt.ItemIsUserCheckable)
        
        # don't allow it to be selected
        self.setFlags(self.flags() & ~QtCore.Qt.ItemIsSelectable)
        
        # set unchecked initially
        self.setCheckState(QtCore.Qt.Checked)
        
        # store bond pair
        self.symbol = symbol
        
        # set text
        if name is not None:
            self.setText("%s - %s" % (symbol, name))
        
        else:
            self.setText("%s" % symbol)

################################################################################

class PointDefectsSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(PointDefectsSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Point defects"
        
        # settings
        self.vacancyRadius = 1.3
        self.showInterstitials = 1
        self.showAntisites = 1
        self.showVacancies = 1
        self.findClusters = 0
        self.neighbourRadius = 3.5
        self.minClusterSize = 3
        self.maxClusterSize = -1
        self.hullCol = [0]*3
        self.hullCol[2] = 1
        self.hullOpacity = 0.5
        self.calculateVolumes = False
        self.calculateVolumesVoro = True
        self.calculateVolumesHull = False
        self.drawConvexHulls = 0
        self.hideDefects = 0
        self.identifySplitInts = 1
        self.vacScaleSize = 0.75
        self.vacOpacity = 0.8
        self.vacSpecular = 0.4
        self.vacSpecularPower = 10
        
        # vacancy radius option
        label = QtGui.QLabel("Vacancy radius ")
        self.vacRadSpinBox = QtGui.QDoubleSpinBox()
        self.vacRadSpinBox.setSingleStep(0.1)
        self.vacRadSpinBox.setMinimum(0.01)
        self.vacRadSpinBox.setMaximum(10.0)
        self.vacRadSpinBox.setValue(self.vacancyRadius)
        self.vacRadSpinBox.valueChanged[float].connect(self.vacRadChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.vacRadSpinBox)
        
#         self.newRow()
        
        # defect type options
        visTypesGroup = QtGui.QGroupBox("Visible types")
        visTypesGroup.setAlignment(QtCore.Qt.AlignHCenter)
        row = self.newRow()
        row.addWidget(visTypesGroup)
        
        visTypesLayout = QtGui.QVBoxLayout(visTypesGroup)
        visTypesLayout.setAlignment(QtCore.Qt.AlignTop)
        visTypesLayout.setContentsMargins(0, 0, 0, 0)
        visTypesLayout.setSpacing(0)
        
        self.intTypeCheckBox = QtGui.QCheckBox(" Interstitials")
        self.intTypeCheckBox.setChecked(1)
        self.intTypeCheckBox.stateChanged[int].connect(self.intVisChanged)
        visTypesLayout.addWidget(self.intTypeCheckBox)
        
        self.vacTypeCheckBox = QtGui.QCheckBox(" Vacancies   ")
        self.vacTypeCheckBox.setChecked(1)
        self.vacTypeCheckBox.stateChanged[int].connect(self.vacVisChanged)
        visTypesLayout.addWidget(self.vacTypeCheckBox)
        
        self.antTypeCheckBox = QtGui.QCheckBox(" Antisites    ")
        self.antTypeCheckBox.setChecked(1)
        self.antTypeCheckBox.stateChanged[int].connect(self.antVisChanged)
        visTypesLayout.addWidget(self.antTypeCheckBox)
        
#         self.newRow()
        
        # identify split ints check box
        self.identifySplitsCheck = QtGui.QCheckBox(" Identify split interstitials")
        self.identifySplitsCheck.setChecked(1)
        self.identifySplitsCheck.stateChanged.connect(self.identifySplitsChanged)
        row = self.newRow()
        row.addWidget(self.identifySplitsCheck)
        
#         self.newRow()
        
        # use acna options
        self.useAcna = False
        self.useAcnaGroup = QtGui.QGroupBox("Use ACNA")
        self.useAcnaGroup.setCheckable(True)
        self.useAcnaGroup.setChecked(False)
#         self.useAcnaGroup.setAlignment(QtCore.Qt.AlignHCenter)
        self.useAcnaGroup.toggled.connect(self.useAcnaToggled)
        
        useAcnaLayout = QtGui.QVBoxLayout(self.useAcnaGroup)
        useAcnaLayout.setAlignment(QtCore.Qt.AlignTop)
        useAcnaLayout.setContentsMargins(0, 0, 0, 0)
        useAcnaLayout.setSpacing(0)
        
        row = self.newRow()
        row.addWidget(self.useAcnaGroup)
        
        self.acnaMaxBondDistance = 5.0
        label = QtGui.QLabel("Max bond distance: ")
        maxBondDistanceSpin = QtGui.QDoubleSpinBox()
        maxBondDistanceSpin.setSingleStep(0.1)
        maxBondDistanceSpin.setMinimum(2.0)
        maxBondDistanceSpin.setMaximum(9.99)
        maxBondDistanceSpin.setValue(self.acnaMaxBondDistance)
        maxBondDistanceSpin.valueChanged[float].connect(self.setAcnaMaxBondDistance)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(maxBondDistanceSpin)
        useAcnaLayout.addWidget(row)
        
        # acna ideal structure ...
        self.acnaStructureType = 1
        label = QtGui.QLabel("Structure: ")
        structureCombo = QtGui.QComboBox()
        filterer = self.parent.filterer
        structureCombo.addItems(filterer.knownStructures)
        structureCombo.setCurrentIndex(self.acnaStructureType)
        structureCombo.currentIndexChanged.connect(self.acnaStructureTypeChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(structureCombo)
        useAcnaLayout.addWidget(row)
        
#         self.newRow()
        
        # find clusters group box
        self.findClustersGroupBox = QtGui.QGroupBox("Find clusters")
        self.findClustersGroupBox.setCheckable(True)
        self.findClustersGroupBox.setChecked(False)
#         self.findClustersGroupBox.setAlignment(QtCore.Qt.AlignHCenter)
        self.findClustersGroupBox.toggled.connect(self.findClustersChanged)
        
        findClustersLayout = QtGui.QVBoxLayout(self.findClustersGroupBox)
        findClustersLayout.setAlignment(QtCore.Qt.AlignTop)
        findClustersLayout.setContentsMargins(0, 0, 0, 0)
        findClustersLayout.setSpacing(0)
        
        row = self.newRow()
        row.addWidget(self.findClustersGroupBox)
        
        # neighbour rad spin box
        label = QtGui.QLabel("Neighbour radius ")
        self.nebRadSpinBox = QtGui.QDoubleSpinBox()
        self.nebRadSpinBox.setSingleStep(0.01)
        self.nebRadSpinBox.setMinimum(0.01)
        self.nebRadSpinBox.setMaximum(100.0)
        self.nebRadSpinBox.setValue(self.neighbourRadius)
        self.nebRadSpinBox.valueChanged[float].connect(self.nebRadChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.nebRadSpinBox)
        findClustersLayout.addWidget(row)
        
        # minimum size spin box
        label = QtGui.QLabel("Minimum cluster size ")
        self.minNumSpinBox = QtGui.QSpinBox()
        self.minNumSpinBox.setMinimum(1)
        self.minNumSpinBox.setMaximum(1000)
        self.minNumSpinBox.setValue(self.minClusterSize)
        self.minNumSpinBox.valueChanged[int].connect(self.minNumChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.minNumSpinBox)
        findClustersLayout.addWidget(row)
        
        # maximum size spin box
        label = QtGui.QLabel("Maximum cluster size ")
        self.maxNumSpinBox = QtGui.QSpinBox()
        self.maxNumSpinBox.setMinimum(-1)
        self.maxNumSpinBox.setMaximum(999999)
        self.maxNumSpinBox.setValue(self.maxClusterSize)
        self.maxNumSpinBox.valueChanged[int].connect(self.maxNumChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.maxNumSpinBox)
        findClustersLayout.addWidget(row)
        
        # calculate volume group box
        self.calcVolsGroup = QtGui.QGroupBox("Calculate volumes")
        self.calcVolsGroup.setCheckable(True)
        self.calcVolsGroup.setChecked(False)
#         self.calcVolsGroup.setAlignment(QtCore.Qt.AlignHCenter)
        self.calcVolsGroup.toggled.connect(self.calcVolsChanged)
        
        calcVolsLayout = QtGui.QVBoxLayout(self.calcVolsGroup)
        calcVolsLayout.setAlignment(QtCore.Qt.AlignTop)
        calcVolsLayout.setContentsMargins(0, 0, 0, 0)
        calcVolsLayout.setSpacing(0)
        
        # radio buttons
        self.convHullVolRadio = QtGui.QRadioButton("Use volume of convex hull", parent=self.calcVolsGroup)
        self.convHullVolRadio.toggled.connect(self.calcVolsChanged)
        self.voroVolRadio = QtGui.QRadioButton("Sum Voronoi volumes", parent=self.calcVolsGroup)
        self.voroVolRadio.setChecked(True)
        
        calcVolsLayout.addWidget(self.convHullVolRadio)
        calcVolsLayout.addWidget(self.voroVolRadio)
        
        self.newDisplayRow()
        
        row = genericForm.FormRow()
        row.addWidget(self.calcVolsGroup)
        findClustersLayout.addWidget(self.calcVolsGroup)
        
#         self.newRow()
        
        # filter species group
        self.filterSpecies = False
        self.filterSpeciesGroup = QtGui.QGroupBox("Filter species")
        self.filterSpeciesGroup.setCheckable(True)
        self.filterSpeciesGroup.setChecked(self.filterSpecies)
        self.filterSpeciesGroup.toggled.connect(self.filterSpeciesToggled)
        row = self.newRow()
        row.addWidget(self.filterSpeciesGroup)
        
        filterSpeciesGroupLayout = QtGui.QVBoxLayout()
#        filterSpeciesGroupLayout.setSpacing(0)
#        filterSpeciesGroupLayout.setContentsMargins(0, 0, 0, 0)
        filterSpeciesGroupLayout.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignHCenter)
        self.filterSpeciesGroup.setLayout(filterSpeciesGroupLayout)
        
        self.specieList = QtGui.QListWidget(self)
        self.specieList.setFixedHeight(100)
        self.specieList.setFixedWidth(120)
        filterSpeciesGroupLayout.addWidget(self.specieList)
        
        self.filterSpeciesGroup.setLayout(filterSpeciesGroupLayout)
        
        # draw hulls group box
        self.drawHullsGroupBox = QtGui.QGroupBox(" Draw convex hulls")
        self.drawHullsGroupBox.setCheckable(True)
        self.drawHullsGroupBox.setChecked(False)
        self.drawHullsGroupBox.setAlignment(QtCore.Qt.AlignHCenter)
        self.drawHullsGroupBox.toggled.connect(self.drawHullsChanged)
        
        drawHullsLayout = QtGui.QVBoxLayout(self.drawHullsGroupBox)
        drawHullsLayout.setAlignment(QtCore.Qt.AlignTop)
        drawHullsLayout.setContentsMargins(0, 0, 0, 0)
        drawHullsLayout.setSpacing(0)
        
        row = self.newDisplayRow()
        row.addWidget(self.drawHullsGroupBox)
        
        # hull colour
        label = QtGui.QLabel("Hull colour  ")
        
        col = QtGui.QColor(self.hullCol[0]*255.0, self.hullCol[1]*255.0, self.hullCol[2]*255.0)
        self.hullColourButton = QtGui.QPushButton("")
        self.hullColourButton.setFixedWidth(50)
        self.hullColourButton.setFixedHeight(30)
        self.hullColourButton.setStyleSheet("QPushButton { background-color: %s }" % col.name())
        self.hullColourButton.clicked.connect(self.showColourDialog)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.hullColourButton)
        drawHullsLayout.addWidget(row)
        
        # hull opacity
        label = QtGui.QLabel("Hull opacity ")
        
        self.hullOpacitySpinBox = QtGui.QDoubleSpinBox()
        self.hullOpacitySpinBox.setSingleStep(0.01)
        self.hullOpacitySpinBox.setMinimum(0.01)
        self.hullOpacitySpinBox.setMaximum(1.0)
        self.hullOpacitySpinBox.setValue(self.hullOpacity)
        self.hullOpacitySpinBox.valueChanged[float].connect(self.hullOpacityChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.hullOpacitySpinBox)
        drawHullsLayout.addWidget(row)
        
        # hide atoms
        self.hideAtomsCheckBox = QtGui.QCheckBox(" Hide defects")
        self.hideAtomsCheckBox.stateChanged.connect(self.hideDefectsChanged)
        
        row = genericForm.FormRow()
        row.addWidget(self.hideAtomsCheckBox)
        drawHullsLayout.addWidget(row)
        
        # vac display settings
        vacForm = genericForm.GenericForm(self, 0, "Vac display settings")
        vacForm.show()
        
#        self.vacScaleSize = 0.75
#        self.vacOpacity = 0.8
#        self.vacSpecular = 0.4
#        self.vacSpecularPower = 10
        
        # scale size
        vacScaleSizeSpin = QtGui.QDoubleSpinBox()
        vacScaleSizeSpin.setMinimum(0.1)
        vacScaleSizeSpin.setMaximum(2.0)
        vacScaleSizeSpin.setSingleStep(0.1)
        vacScaleSizeSpin.setValue(self.vacScaleSize)
        vacScaleSizeSpin.valueChanged.connect(self.vacScaleSizeChanged)
        
        row = vacForm.newRow()
        row.addWidget(QtGui.QLabel("Scale size:"))
        row.addWidget(vacScaleSizeSpin)
        
        # opacity
        vacOpacitySpin = QtGui.QDoubleSpinBox()
        vacOpacitySpin.setMinimum(0.01)
        vacOpacitySpin.setMaximum(1.0)
        vacOpacitySpin.setSingleStep(0.01)
        vacOpacitySpin.setValue(self.vacOpacity)
        vacOpacitySpin.valueChanged.connect(self.vacOpacityChanged)
        
        row = vacForm.newRow()
        row.addWidget(QtGui.QLabel("Opacity:"))
        row.addWidget(vacOpacitySpin)
        
        # specular
        vacSpecularSpin = QtGui.QDoubleSpinBox()
        vacSpecularSpin.setMinimum(0.01)
        vacSpecularSpin.setMaximum(1.0)
        vacSpecularSpin.setSingleStep(0.01)
        vacSpecularSpin.setValue(self.vacSpecular)
        vacSpecularSpin.valueChanged.connect(self.vacSpecularChanged)
        
        row = vacForm.newRow()
        row.addWidget(QtGui.QLabel("Specular:"))
        row.addWidget(vacSpecularSpin)
        
        # specular power
        vacSpecularPowerSpin = QtGui.QDoubleSpinBox()
        vacSpecularPowerSpin.setMinimum(0)
        vacSpecularPowerSpin.setMaximum(100)
        vacSpecularPowerSpin.setSingleStep(0.1)
        vacSpecularPowerSpin.setValue(self.vacSpecularPower)
        vacSpecularPowerSpin.valueChanged.connect(self.vacSpecularPowerChanged)
        
        row = vacForm.newRow()
        row.addWidget(QtGui.QLabel("Specular power:"))
        row.addWidget(vacSpecularPowerSpin)
        
        row = self.newDisplayRow()
        row.addWidget(vacForm)
        
        self.drawDisplacementVectors = False
        self.bondThicknessVTK = 0.4
        self.bondThicknessPOV = 0.4
        self.bondNumSides = 5
        
        # draw displacement vector settings
        self.drawVectorsGroup = QtGui.QGroupBox("Draw displacement vectors")
        self.drawVectorsGroup.setCheckable(True)
        self.drawVectorsGroup.setChecked(False)
        self.drawVectorsGroup.setEnabled(False)
        self.drawVectorsGroup.toggled.connect(self.drawVectorsChanged)
        
        grpLayout = QtGui.QVBoxLayout(self.drawVectorsGroup)
        grpLayout.setAlignment(QtCore.Qt.AlignTop)
        grpLayout.setContentsMargins(0,0,0,0)
        grpLayout.setSpacing(0)
        
        # thickness
        bondThicknessGroup = QtGui.QGroupBox("Bond thickness")
        bondThicknessGroup.setAlignment(QtCore.Qt.AlignCenter)
        bondThicknessLayout = QtGui.QVBoxLayout()
        bondThicknessLayout.setContentsMargins(0,0,0,0)
        bondThicknessLayout.setSpacing(0)
        bondThicknessGroup.setLayout(bondThicknessLayout)
        grpLayout.addWidget(bondThicknessGroup)
        
        # vtk
        vtkThickSpin = QtGui.QDoubleSpinBox()
        vtkThickSpin.setMinimum(0.01)
        vtkThickSpin.setMaximum(10)
        vtkThickSpin.setSingleStep(0.01)
        vtkThickSpin.setValue(self.bondThicknessVTK)
        vtkThickSpin.valueChanged.connect(self.vtkThickChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(QtGui.QLabel("VTK:"))
        row.addWidget(vtkThickSpin)
        bondThicknessLayout.addLayout(row)
        
        # pov
        povThickSpin = QtGui.QDoubleSpinBox()
        povThickSpin.setMinimum(0.01)
        povThickSpin.setMaximum(10)
        povThickSpin.setSingleStep(0.01)
        povThickSpin.setValue(self.bondThicknessPOV)
        povThickSpin.valueChanged.connect(self.povThickChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(QtGui.QLabel("POV:"))
        row.addWidget(povThickSpin)
        bondThicknessLayout.addLayout(row)
        
        # num sides group
        numSidesGroup = QtGui.QGroupBox("Number of sides")
        numSidesGroup.setAlignment(QtCore.Qt.AlignCenter)
        numSidesLayout = QtGui.QVBoxLayout()
        numSidesLayout.setContentsMargins(0,0,0,0)
        numSidesLayout.setSpacing(0)
        numSidesGroup.setLayout(numSidesLayout)
        grpLayout.addWidget(numSidesGroup)
        
        # num sides
        numSidesSpin = QtGui.QSpinBox()
        numSidesSpin.setMinimum(3)
        numSidesSpin.setMaximum(999)
        numSidesSpin.setSingleStep(1)
        numSidesSpin.setValue(self.bondNumSides)
        numSidesSpin.valueChanged.connect(self.numSidesChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(numSidesSpin)
        numSidesLayout.addLayout(row)
        
        row = self.newDisplayRow()
        row.addWidget(self.drawVectorsGroup)
        
        self.refresh()
    
    def acnaStructureTypeChanged(self, index):
        """
        ACNA structure type has changed
        
        """
        self.acnaStructureType = index
    
    def setAcnaMaxBondDistance(self, val):
        """
        Set max bond distance for ACNA
        
        """
        self.acnaMaxBondDistance = val
    
    def useAcnaToggled(self, state):
        """
        Use ACNA toggled
        
        """
        self.useAcna = state
    
    def numSidesChanged(self, val):
        """
        Number of sides changed.
        
        """
        self.bondNumSides = val
    
    def vtkThickChanged(self, val):
        """
        VTK thickness changed.
        
        """
        self.bondThicknessVTK = val
    
    def povThickChanged(self, val):
        """
        POV thickness changed.
        
        """
        self.bondThicknessPOV = val
    
    def drawVectorsChanged(self, drawVectors):
        """
        Draw displacement vectors toggled
        
        """
        self.drawDisplacementVectors = drawVectors
        self.logger.debug("Draw defect displacement vectors: %r", self.drawDisplacementVectors)
    
    def vacSpecularPowerChanged(self, val):
        """
        Vac specular power changed.
        
        """
        self.vacSpecularPower = val
    
    def vacSpecularChanged(self, val):
        """
        Vac specular changed.
        
        """
        self.vacSpecular = val
    
    def vacOpacityChanged(self, val):
        """
        Vac opacity changed.
        
        """
        self.vacOpacity = val
    
    def vacScaleSizeChanged(self, val):
        """
        Vac scale size changed.
        
        """
        self.vacScaleSize = val
    
    def identifySplitsChanged(self, state):
        """
        Identity splits changed.
        
        """
        if self.identifySplitsCheck.isChecked():
            self.identifySplitInts = 1
        
        else:
            self.identifySplitInts = 0
    
    def hideDefectsChanged(self, val):
        """
        Hide atoms check changed.
        
        """
        if self.hideAtomsCheckBox.isChecked():
            self.hideDefects = 1
        
        else:
            self.hideDefects = 0
    
    def minNumChanged(self, val):
        """
        Change min cluster size.
        
        """
        self.minClusterSize = val
    
    def maxNumChanged(self, val):
        """
        Change max cluster size.
        
        """
        self.maxClusterSize = val
    
    def nebRadChanged(self, val):
        """
        Change neighbour radius.
        
        """
        self.neighbourRadius = val
    
    def findClustersChanged(self, findClusters):
        """
        Change find volumes setting.
        
        """
        if findClusters:
            self.findClusters = 1
        else:
            self.findClusters = 0
    
    def vacRadChanged(self, val):
        """
        Update vacancy radius
        
        """
        self.vacancyRadius = val
    
    def intVisChanged(self, val):
        """
        Change visibility of interstitials
        
        """
        if self.intTypeCheckBox.isChecked():
            self.showInterstitials = 1
        else:
            self.showInterstitials = 0
    
    def vacVisChanged(self, val):
        """
        Change visibility of vacancies
        
        """
        if self.vacTypeCheckBox.isChecked():
            self.showVacancies = 1
        else:
            self.showVacancies = 0
    
    def antVisChanged(self, val):
        """
        Change visibility of antisites
        
        """
        if self.antTypeCheckBox.isChecked():
            self.showAntisites = 1
        else:
            self.showAntisites = 0
    
    def filterSpeciesToggled(self, filterSpecies):
        """
        Filter species toggled
        
        """
        self.filterSpecies = filterSpecies
    
    def getVisibleSpecieList(self):
        """
        Return list of visible species
        
        """
        visibleSpecieList = []
        if self.filterSpecies:
            for i in xrange(self.specieList.count()):
                item = self.specieList.item(i)
                if item.checkState() == QtCore.Qt.Checked:
                    visibleSpecieList.append(item.symbol)
        
        else:
            for i in xrange(self.specieList.count()):
                item = self.specieList.item(i)
                visibleSpecieList.append(item.symbol)
        
        return visibleSpecieList
    
    def refresh(self):
        """
        Refresh the specie list
        
        """
        self.logger.debug("Refreshing point defect filter options")
        
        refState = self.pipelinePage.refState
        inputState = self.pipelinePage.inputState
        refSpecieList = refState.specieList
        inputSpecieList = inputState.specieList
        
        # set of added species
        currentSpecies = set()
        
        # remove species that don't exist
        num = self.specieList.count()
        for i in xrange(num - 1, -1, -1):
            item = self.specieList.item(i)
            
            # remove if doesn't exist both ref and input
            if item.symbol not in inputSpecieList and item.symbol not in refSpecieList:
                self.logger.debug("  Removing specie option: %s", item.symbol)
                self.specieList.takeItem(i) # does this delete it?
            
            else:
                currentSpecies.add(item.symbol)
        
        # unique species from ref/input
        combinedSpecieList = list(inputSpecieList) + list(refSpecieList)
        uniqueCurrentSpecies = set(combinedSpecieList)
        
        # add species that aren't already added
        for sym in uniqueCurrentSpecies:
            if sym in currentSpecies:
                self.logger.debug("  Keeping specie option: %s", sym)
            
            else:
                self.logger.debug("  Adding specie option: %s", sym)
                item = SpecieListItem(sym)
                self.specieList.addItem(item)
        
        # enable/disable draw vectors
        if inputState.NAtoms == refState.NAtoms:
            self.drawVectorsGroup.setEnabled(True)
        else:
            self.drawVectorsGroup.setEnabled(False)
    
    def drawHullsChanged(self, drawHulls):
        """
        Change draw hulls setting.
        
        """
        if drawHulls:
            self.drawConvexHulls = 1
        else:
            self.drawConvexHulls = 0
    
    def hullOpacityChanged(self, val):
        """
        Change hull opacity setting.
        
        """
        self.hullOpacity = val
    
    def showColourDialog(self):
        """
        Show hull colour dialog.
        
        """
        col = QtGui.QColorDialog.getColor()
        
        if col.isValid():
            self.hullColourButton.setStyleSheet("QPushButton { background-color: %s }" % col.name())
            
            self.hullCol[0] = float(col.red()) / 255.0
            self.hullCol[1] = float(col.green()) / 255.0
            self.hullCol[2] = float(col.blue()) / 255.0
    
    def calcVolsChanged(self, val):
        """
        Changed calc vols.
        
        """
        if self.calcVolsGroup.isChecked():
            self.calculateVolumes = True
        else:
            self.calculateVolumes = False
        
        if self.convHullVolRadio.isChecked():
            self.calculateVolumesHull = True
        else:
            self.calculateVolumesHull = False
        
        if self.voroVolRadio.isChecked():
            self.calculateVolumesVoro = True
        else:
            self.calculateVolumesVoro = False

################################################################################
class ClusterSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(ClusterSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Clusters"
        
        self.minClusterSize = 8
        self.maxClusterSize = -1
        self.drawConvexHulls = 0
        self.neighbourRadius = 5.0
        self.calculateVolumes = False
        self.calculateVolumesVoro = True
        self.calculateVolumesHull = False
        self.hullCol = [0]*3
        self.hullCol[2] = 1
        self.hullOpacity = 0.5
        self.hideAtoms = 0
        
        # neighbour rad spin box
        label = QtGui.QLabel("Neighbour radius ")
        self.nebRadSpinBox = QtGui.QDoubleSpinBox()
        self.nebRadSpinBox.setSingleStep(0.01)
        self.nebRadSpinBox.setMinimum(0.01)
        self.nebRadSpinBox.setMaximum(100.0)
        self.nebRadSpinBox.setValue(self.neighbourRadius)
        self.nebRadSpinBox.valueChanged.connect(self.nebRadChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.nebRadSpinBox)
        
        # minimum size spin box
        label = QtGui.QLabel("Minimum cluster size ")
        self.minNumSpinBox = QtGui.QSpinBox()
        self.minNumSpinBox.setMinimum(1)
        self.minNumSpinBox.setMaximum(1000)
        self.minNumSpinBox.setValue(self.minClusterSize)
        self.minNumSpinBox.valueChanged.connect(self.minNumChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.minNumSpinBox)
        
        # maximum size spin box
        label = QtGui.QLabel("Maximum cluster size ")
        self.maxNumSpinBox = QtGui.QSpinBox()
        self.maxNumSpinBox.setMinimum(-1)
        self.maxNumSpinBox.setMaximum(999999)
        self.maxNumSpinBox.setValue(self.maxClusterSize)
        self.maxNumSpinBox.valueChanged.connect(self.maxNumChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxNumSpinBox)
                
        # draw hulls group box
        self.drawHullsGroupBox = QtGui.QGroupBox("Draw convex hulls")
        self.drawHullsGroupBox.setCheckable(True)
        self.drawHullsGroupBox.setChecked(False)
#         self.drawHullsGroupBox.setAlignment(QtCore.Qt.AlignHCenter)
        self.drawHullsGroupBox.toggled.connect(self.drawHullsChanged)
        
        drawHullsLayout = QtGui.QVBoxLayout(self.drawHullsGroupBox)
        drawHullsLayout.setAlignment(QtCore.Qt.AlignTop)
        drawHullsLayout.setContentsMargins(0, 0, 0, 0)
        drawHullsLayout.setSpacing(0)
        
        row = self.newDisplayRow()
        row.addWidget(self.drawHullsGroupBox)
        
        # hull colour
        label = QtGui.QLabel("Hull colour  ")
        
        col = QtGui.QColor(self.hullCol[0]*255.0, self.hullCol[1]*255.0, self.hullCol[2]*255.0)
        self.hullColourButton = QtGui.QPushButton("")
        self.hullColourButton.setFixedWidth(50)
        self.hullColourButton.setFixedHeight(30)
        self.hullColourButton.setStyleSheet("QPushButton { background-color: %s }" % col.name())
        self.hullColourButton.clicked.connect(self.showColourDialog)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.hullColourButton)
        drawHullsLayout.addWidget(row)
        
        # hull opacity
        label = QtGui.QLabel("Hull opacity ")
        
        self.hullOpacitySpinBox = QtGui.QDoubleSpinBox()
        self.hullOpacitySpinBox.setSingleStep(0.01)
        self.hullOpacitySpinBox.setMinimum(0.01)
        self.hullOpacitySpinBox.setMaximum(1.0)
        self.hullOpacitySpinBox.setValue(self.hullOpacity)
        self.hullOpacitySpinBox.valueChanged.connect(self.hullOpacityChanged)
        
        row = genericForm.FormRow()
        row.addWidget(label)
        row.addWidget(self.hullOpacitySpinBox)
        drawHullsLayout.addWidget(row)
        
        # hide atoms
        self.hideAtomsCheckBox = QtGui.QCheckBox(" Hide atoms")
        self.hideAtomsCheckBox.stateChanged.connect(self.hideAtomsChanged)
        
        row = genericForm.FormRow()
        row.addWidget(self.hideAtomsCheckBox)
        drawHullsLayout.addWidget(row)
        
        # calculate volume group box
        self.calcVolsGroup = QtGui.QGroupBox("Calculate volumes")
        self.calcVolsGroup.setCheckable(True)
        self.calcVolsGroup.setChecked(False)
#         self.calcVolsGroup.setAlignment(QtCore.Qt.AlignHCenter)
        self.calcVolsGroup.toggled.connect(self.calcVolsChanged)
        
        calcVolsLayout = QtGui.QVBoxLayout(self.calcVolsGroup)
        calcVolsLayout.setAlignment(QtCore.Qt.AlignTop)
        calcVolsLayout.setContentsMargins(0, 0, 0, 0)
        calcVolsLayout.setSpacing(0)
        
        self.newRow()
        row = self.newRow()
        row.addWidget(self.calcVolsGroup)
        
        # radio buttons
        self.convHullVolRadio = QtGui.QRadioButton("Use volume of convex hull", parent=self.calcVolsGroup)
        self.convHullVolRadio.toggled.connect(self.calcVolsChanged)
        
        self.voroVolRadio = QtGui.QRadioButton("Sum Voronoi volumes", parent=self.calcVolsGroup)
#         self.voroVolRadio.toggled.connect(self.calcVolsChanged)
        
        self.voroVolRadio.setChecked(True)
        
        calcVolsLayout.addWidget(self.convHullVolRadio)
        calcVolsLayout.addWidget(self.voroVolRadio)
    
    def hideAtomsChanged(self, val):
        """
        Hide atoms check changed.
        
        """
        if self.hideAtomsCheckBox.isChecked():
            self.hideAtoms = 1
        
        else:
            self.hideAtoms = 0
    
    def hullOpacityChanged(self, val):
        """
        Change hull opacity setting.
        
        """
        self.hullOpacity = val
    
    def showColourDialog(self):
        """
        Show hull colour dialog.
        
        """
        col = QtGui.QColorDialog.getColor()
        
        if col.isValid():
            self.hullColourButton.setStyleSheet("QPushButton { background-color: %s }" % col.name())
            
            self.hullCol[0] = float(col.red()) / 255.0
            self.hullCol[1] = float(col.green()) / 255.0
            self.hullCol[2] = float(col.blue()) / 255.0
    
    def calcVolsChanged(self, val):
        """
        Changed calc vols.
        
        """
        if self.calcVolsGroup.isChecked():
            self.calculateVolumes = True
        else:
            self.calculateVolumes = False
        
        if self.convHullVolRadio.isChecked():
            self.calculateVolumesHull = True
        else:
            self.calculateVolumesHull = False
        
        if self.voroVolRadio.isChecked():
            self.calculateVolumesVoro = True
        else:
            self.calculateVolumesVoro = False
    
    def minNumChanged(self, val):
        """
        Change min cluster size.
        
        """
        self.minClusterSize = val
    
    def maxNumChanged(self, val):
        """
        Change max cluster size.
        
        """
        self.maxClusterSize = val
    
    def nebRadChanged(self, val):
        """
        Change neighbour radius.
        
        """
        self.neighbourRadius = val
    
    def drawHullsChanged(self, drawHulls):
        """
        Change draw hulls setting.
        
        """
        if drawHulls:
            self.drawConvexHulls = 1
        else:
            self.drawConvexHulls = 0


################################################################################
class DisplacementSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(DisplacementSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Displacement"
        
        self.minDisplacement = 1.2
        self.maxDisplacement = 1000.0
        self.bondThicknessVTK = 0.4
        self.bondThicknessPOV = 0.4
        self.bondNumSides = 5
        self.drawDisplacementVectors = False
        
        # draw displacement vector settings
        self.drawVectorsGroup = QtGui.QGroupBox("Draw displacement vectors")
        self.drawVectorsGroup.setCheckable(True)
        self.drawVectorsGroup.setChecked(False)
        self.drawVectorsGroup.toggled.connect(self.drawVectorsChanged)
        
        grpLayout = QtGui.QVBoxLayout(self.drawVectorsGroup)
        grpLayout.setAlignment(QtCore.Qt.AlignTop)
        
        # thickness
        bondThicknessGroup = QtGui.QGroupBox("Bond thickness")
        bondThicknessGroup.setAlignment(QtCore.Qt.AlignCenter)
        bondThicknessLayout = QtGui.QVBoxLayout()
        bondThicknessGroup.setLayout(bondThicknessLayout)
        grpLayout.addWidget(bondThicknessGroup)
        
        # vtk
        vtkThickSpin = QtGui.QDoubleSpinBox()
        vtkThickSpin.setMinimum(0.01)
        vtkThickSpin.setMaximum(10)
        vtkThickSpin.setSingleStep(0.01)
        vtkThickSpin.setValue(self.bondThicknessVTK)
        vtkThickSpin.valueChanged.connect(self.vtkThickChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(QtGui.QLabel("VTK:"))
        row.addWidget(vtkThickSpin)
        bondThicknessLayout.addLayout(row)
        
        # pov
        povThickSpin = QtGui.QDoubleSpinBox()
        povThickSpin.setMinimum(0.01)
        povThickSpin.setMaximum(10)
        povThickSpin.setSingleStep(0.01)
        povThickSpin.setValue(self.bondThicknessPOV)
        povThickSpin.valueChanged.connect(self.povThickChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(QtGui.QLabel("POV:"))
        row.addWidget(povThickSpin)
        bondThicknessLayout.addLayout(row)
        
        # num sides group
        numSidesGroup = QtGui.QGroupBox("Number of sides")
        numSidesGroup.setAlignment(QtCore.Qt.AlignCenter)
        numSidesLayout = QtGui.QVBoxLayout()
        numSidesGroup.setLayout(numSidesLayout)
        grpLayout.addWidget(numSidesGroup)
        
        # num sides
        numSidesSpin = QtGui.QSpinBox()
        numSidesSpin.setMinimum(3)
        numSidesSpin.setMaximum(999)
        numSidesSpin.setSingleStep(1)
        numSidesSpin.setValue(self.bondNumSides)
        numSidesSpin.valueChanged.connect(self.numSidesChanged)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(numSidesSpin)
        numSidesLayout.addLayout(row)
        
        row = self.newDisplayRow()
        row.addWidget(self.drawVectorsGroup)
        
        # filtering group
        groupLayout = self.addFilteringGroupBox(slot=self.filteringToggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minDisplacementSpinBox = QtGui.QDoubleSpinBox()
        self.minDisplacementSpinBox.setSingleStep(0.1)
        self.minDisplacementSpinBox.setMinimum(0.0)
        self.minDisplacementSpinBox.setMaximum(9999.0)
        self.minDisplacementSpinBox.setValue(self.minDisplacement)
        self.minDisplacementSpinBox.valueChanged.connect(self.setMinDisplacement)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minDisplacementSpinBox)
        groupLayout.addLayout(row)
        
        label = QtGui.QLabel("Max:")
        self.maxDisplacementSpinBox = QtGui.QDoubleSpinBox()
        self.maxDisplacementSpinBox.setSingleStep(0.1)
        self.maxDisplacementSpinBox.setMinimum(0.0)
        self.maxDisplacementSpinBox.setMaximum(9999.0)
        self.maxDisplacementSpinBox.setValue(self.maxDisplacement)
        self.maxDisplacementSpinBox.valueChanged.connect(self.setMaxDisplacement)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxDisplacementSpinBox)
        groupLayout.addLayout(row)
    
    def numSidesChanged(self, val):
        """
        Number of sides changed.
        
        """
        self.bondNumSides = val
    
    def vtkThickChanged(self, val):
        """
        VTK thickness changed.
        
        """
        self.bondThicknessVTK = val
    
    def povThickChanged(self, val):
        """
        POV thickness changed.
        
        """
        self.bondThicknessPOV = val
    
    def drawVectorsChanged(self, drawVectors):
        """
        Draw displacement vectors toggled
        
        """
        self.drawDisplacementVectors = drawVectors
        self.logger.debug("Draw displacement vectors: %r", self.drawDisplacementVectors)
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMinDisplacement(self, val):
        """
        Set the minimum displacement.
        
        """
        self.minDisplacement = val

    def setMaxDisplacement(self, val):
        """
        Set the maximum displacement.
        
        """
        self.maxDisplacement = val


################################################################################
class KineticEnergySettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(KineticEnergySettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Kinetic energy"
        
        self.minKE = -1000.0
        self.maxKE = 1000.0
        
        label = QtGui.QLabel("Min KE ")
        self.minKESpinBox = QtGui.QDoubleSpinBox()
        self.minKESpinBox.setSingleStep(0.1)
        self.minKESpinBox.setMinimum(-9999.0)
        self.minKESpinBox.setMaximum(9999.0)
        self.minKESpinBox.setValue(self.minKE)
        self.minKESpinBox.valueChanged.connect(self.setMinKE)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.minKESpinBox)
        
        label = QtGui.QLabel("Max KE ")
        self.maxKESpinBox = QtGui.QDoubleSpinBox()
        self.maxKESpinBox.setSingleStep(0.1)
        self.maxKESpinBox.setMinimum(-9999.0)
        self.maxKESpinBox.setMaximum(9999.0)
        self.maxKESpinBox.setValue(self.maxKE)
        self.maxKESpinBox.valueChanged.connect(self.setMaxKE)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxKESpinBox)
    
    def setMinKE(self, val):
        """
        Set the minimum KE.
        
        """
        self.minKE = val

    def setMaxKE(self, val):
        """
        Set the maximum KE.
        
        """
        self.maxKE = val


################################################################################
class PotentialEnergySettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(PotentialEnergySettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Potential energy"
        
        self.minPE = -1000.0
        self.maxPE = 1000.0
        
        label = QtGui.QLabel("Min PE ")
        self.minPESpinBox = QtGui.QDoubleSpinBox()
        self.minPESpinBox.setSingleStep(0.1)
        self.minPESpinBox.setMinimum(-9999.0)
        self.minPESpinBox.setMaximum(9999.0)
        self.minPESpinBox.setValue(self.minPE)
        self.minPESpinBox.valueChanged.connect(self.setMinPE)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.minPESpinBox)
        
        label = QtGui.QLabel("Max PE ")
        self.maxPESpinBox = QtGui.QDoubleSpinBox()
        self.maxPESpinBox.setSingleStep(0.1)
        self.maxPESpinBox.setMinimum(-9999.0)
        self.maxPESpinBox.setMaximum(9999.0)
        self.maxPESpinBox.setValue(self.maxPE)
        self.maxPESpinBox.valueChanged.connect(self.setMaxPE)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxPESpinBox)
    
    def setMinPE(self, val):
        """
        Set the minimum PE.
        
        """
        self.minPE = val

    def setMaxPE(self, val):
        """
        Set the maximum PE.
        
        """
        self.maxPE = val


################################################################################
class ChargeSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(ChargeSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Charge"
        
        self.minCharge = -100.0
        self.maxCharge = 100.0
        
        label = QtGui.QLabel("Min charge ")
        self.minChargeSpinBox = QtGui.QDoubleSpinBox()
        self.minChargeSpinBox.setSingleStep(0.1)
        self.minChargeSpinBox.setMinimum(-999.0)
        self.minChargeSpinBox.setMaximum(999.0)
        self.minChargeSpinBox.setValue(self.minCharge)
        self.minChargeSpinBox.valueChanged.connect(self.setMinCharge)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.minChargeSpinBox)
        
        label = QtGui.QLabel("Max charge ")
        self.maxChargeSpinBox = QtGui.QDoubleSpinBox()
        self.maxChargeSpinBox.setSingleStep(0.1)
        self.maxChargeSpinBox.setMinimum(-999.0)
        self.maxChargeSpinBox.setMaximum(999.0)
        self.maxChargeSpinBox.setValue(self.maxCharge)
        self.maxChargeSpinBox.valueChanged.connect(self.setMaxCharge)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxChargeSpinBox)
    
    def setMinCharge(self, val):
        """
        Set the minimum charge.
        
        """
        self.minCharge = val

    def setMaxCharge(self, val):
        """
        Set the maximum charge.
        
        """
        self.maxCharge = val

################################################################################

class SliceSettingsDialog(GenericSettingsDialog):
    """
    Slice filter settings.
    
    """
    def __init__(self, mainWindow, title, parent=None):
        super(SliceSettingsDialog, self).__init__(title, parent)
        
        # slice plane
        self.slicePlane = slicePlane.SlicePlane(self.pipelinePage)
        
        # defaults
        lattice = self.pipelinePage.inputState
        self.x0 = lattice.cellDims[0] / 2.0
        self.y0 = lattice.cellDims[1] / 2.0
        self.z0 = lattice.cellDims[2] / 2.0
        self.xn = 1.0
        self.yn = 0.0
        self.zn = 0.0
        self.invert = 0
        self.showSlicePlaneChecked = False
        
        # plane centre group box
        planeCentreGroup = QtGui.QGroupBox("Plane centre")
        planeCentreGroup.setAlignment(QtCore.Qt.AlignHCenter)
        
        planeCentreLayout = QtGui.QVBoxLayout(planeCentreGroup)
        planeCentreLayout.setAlignment(QtCore.Qt.AlignTop)
        planeCentreLayout.setContentsMargins(0, 0, 0, 0)
        planeCentreLayout.setSpacing(0)
        
        # spin boxes
        x0SpinBox = QtGui.QDoubleSpinBox()
        x0SpinBox.setSingleStep(1)
        x0SpinBox.setMinimum(-1000)
        x0SpinBox.setMaximum(1000)
        x0SpinBox.setValue(self.x0)
        x0SpinBox.valueChanged.connect(self.x0Changed)
        
        y0SpinBox = QtGui.QDoubleSpinBox()
        y0SpinBox.setSingleStep(1)
        y0SpinBox.setMinimum(-1000)
        y0SpinBox.setMaximum(1000)
        y0SpinBox.setValue(self.y0)
        y0SpinBox.valueChanged.connect(self.y0Changed)
        
        z0SpinBox = QtGui.QDoubleSpinBox()
        z0SpinBox.setSingleStep(1)
        z0SpinBox.setMinimum(-1000)
        z0SpinBox.setMaximum(1000)
        z0SpinBox.setValue(self.z0)
        z0SpinBox.valueChanged.connect(self.z0Changed)
        
        # row
        row = QtGui.QHBoxLayout()
        row.setAlignment(QtCore.Qt.AlignHCenter)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(x0SpinBox)
        row.addWidget(y0SpinBox)
        row.addWidget(z0SpinBox)
        
        planeCentreLayout.addLayout(row)
        
        row = self.newRow()
        row.addWidget(planeCentreGroup)
        
        # plane normal group box
        planeNormalGroup = QtGui.QGroupBox("Plane normal")
        planeNormalGroup.setAlignment(QtCore.Qt.AlignHCenter)
        
        planeNormalLayout = QtGui.QVBoxLayout(planeNormalGroup)
        planeNormalLayout.setAlignment(QtCore.Qt.AlignTop)
        planeNormalLayout.setContentsMargins(0, 0, 0, 0)
        planeNormalLayout.setSpacing(0)
        
        # spin boxes
        xnSpinBox = QtGui.QDoubleSpinBox()
        xnSpinBox.setSingleStep(0.1)
        xnSpinBox.setMinimum(-10)
        xnSpinBox.setMaximum(10)
        xnSpinBox.setValue(self.xn)
        xnSpinBox.valueChanged.connect(self.xnChanged)
        
        ynSpinBox = QtGui.QDoubleSpinBox()
        ynSpinBox.setSingleStep(0.1)
        ynSpinBox.setMinimum(-10)
        ynSpinBox.setMaximum(10)
        ynSpinBox.setValue(self.yn)
        ynSpinBox.valueChanged.connect(self.ynChanged)
        
        znSpinBox = QtGui.QDoubleSpinBox()
        znSpinBox.setSingleStep(0.1)
        znSpinBox.setMinimum(-10)
        znSpinBox.setMaximum(10)
        znSpinBox.setValue(self.zn)
        znSpinBox.valueChanged.connect(self.znChanged)
        
        # row
        row = QtGui.QHBoxLayout()
        row.setAlignment(QtCore.Qt.AlignHCenter)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(xnSpinBox)
        row.addWidget(ynSpinBox)
        row.addWidget(znSpinBox)
        
        planeNormalLayout.addLayout(row)
        
        row = self.newRow()
        row.addWidget(planeNormalGroup)
        
        # invert
        self.invertCheck = QtGui.QCheckBox("Invert selection")
        self.invertCheck.stateChanged.connect(self.changeInvert)
        
        row = self.newRow()
        row.addWidget(self.invertCheck)
        
        # show slice plane
        self.showSlicePlaneCheck = QtGui.QCheckBox("Show slice plane")
        self.showSlicePlaneCheck.stateChanged.connect(self.showPlaneChanged)
        
        row = self.newRow()
        row.addWidget(self.showSlicePlaneCheck)
    
    def refresh(self):
        """
        Called whenever new input is loaded.
        
        """
        # need to change min/max of sliders for x0,y0,z0
        pass
    
    def showPlaneChanged(self, state):
        """
        Show slice plane.
        
        """
        if self.showSlicePlaneCheck.isChecked():
            self.showSlicePlaneChecked = True
            self.showSlicePlane()
        else:
            self.showSlicePlaneChecked = False
            self.hideSlicePlane()
    
    def changeInvert(self, state):
        """
        Change invert.
        
        """
        if self.invertCheck.isChecked():
            self.invert = 1
        else:
            self.invert = 0
    
    def x0Changed(self, val):
        """
        x0 changed.
        
        """
        self.x0 = val
        self.showSlicePlane()
    
    def y0Changed(self, val):
        """
        y0 changed.
        
        """
        self.y0 = val
        self.showSlicePlane()
    
    def z0Changed(self, val):
        """
        z0 changed.
        
        """
        self.z0 = val
        self.showSlicePlane()
    
    def xnChanged(self, val):
        """
        xn changed.
        
        """
        self.xn = val
        self.showSlicePlane()
    
    def ynChanged(self, val):
        """
        yn changed.
        
        """
        self.yn = val
        self.showSlicePlane()
    
    def znChanged(self, val):
        """
        zn changed.
        
        """
        self.zn = val
        self.showSlicePlane()
    
    def showSlicePlane(self):
        """
        Update position of slice plane.
        
        """
        if not self.showSlicePlaneChecked:
            return
        
        # first remove it is already shown
        
        
        # args to pass
        p = (self.x0, self.y0, self.z0)
        n = (self.xn, self.yn, self.zn)
        
        # update actor
        self.slicePlane.update(p, n)
        
        # broadcast to renderers
        self.parent.filterTab.broadcastToRenderers("showSlicePlane", args=(self.slicePlane,))
    
    def hideSlicePlane(self):
        """
        Hide the slice plane.
        
        """
        # broadcast to renderers
        self.parent.filterTab.broadcastToRenderers("removeSlicePlane", globalBcast=True)
    
    def closeEvent(self, event):
        """
        Override closeEvent.
        
        """
        if self.showSlicePlaneChecked:
            self.showSlicePlaneCheck.setCheckState(QtCore.Qt.Unchecked)
        
        self.hide()

################################################################################
class AtomIndexSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(AtomIndexSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Atom index"
        
        self.minVal = 0
        self.maxVal = 1000000
        
        groupLayout = self.addFilteringGroupBox(slot=self.filteringToggled, checked=True)
        
        label = QtGui.QLabel("Min:")
        self.minValSpinBox = QtGui.QSpinBox()
        self.minValSpinBox.setSingleStep(1)
        self.minValSpinBox.setMinimum(0)
        self.minValSpinBox.setMaximum(100000000)
        self.minValSpinBox.setValue(self.minVal)
        self.minValSpinBox.valueChanged.connect(self.setMinVal)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minValSpinBox)
        groupLayout.addLayout(row)
        
        label = QtGui.QLabel("Max:")
        self.maxValSpinBox = QtGui.QSpinBox()
        self.maxValSpinBox.setSingleStep(1)
        self.maxValSpinBox.setMinimum(0)
        self.maxValSpinBox.setMaximum(100000000)
        self.maxValSpinBox.setValue(self.maxVal)
        self.maxValSpinBox.valueChanged.connect(self.setMaxVal)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxValSpinBox)
        groupLayout.addLayout(row)
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMinVal(self, val):
        """
        Set the minimum coordination number.
        
        """
        self.minVal = val

    def setMaxVal(self, val):
        """
        Set the maximum coordination number.
        
        """
        self.maxVal = val

################################################################################
class CoordinationNumberSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(CoordinationNumberSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Coordination number"
        
        self.minCoordNum = 0
        self.maxCoordNum = 100
        
        groupLayout = self.addFilteringGroupBox(slot=self.filteringToggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minCoordNumSpinBox = QtGui.QSpinBox()
        self.minCoordNumSpinBox.setSingleStep(1)
        self.minCoordNumSpinBox.setMinimum(0)
        self.minCoordNumSpinBox.setMaximum(999)
        self.minCoordNumSpinBox.setValue(self.minCoordNum)
        self.minCoordNumSpinBox.valueChanged.connect(self.setMinCoordNum)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minCoordNumSpinBox)
        groupLayout.addLayout(row)
        
        label = QtGui.QLabel("Max:")
        self.maxCoordNumSpinBox = QtGui.QSpinBox()
        self.maxCoordNumSpinBox.setSingleStep(1)
        self.maxCoordNumSpinBox.setMinimum(0)
        self.maxCoordNumSpinBox.setMaximum(999)
        self.maxCoordNumSpinBox.setValue(self.maxCoordNum)
        self.maxCoordNumSpinBox.valueChanged.connect(self.setMaxCoordNum)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxCoordNumSpinBox)
        groupLayout.addLayout(row)
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMinCoordNum(self, val):
        """
        Set the minimum coordination number.
        
        """
        self.minCoordNum = val

    def setMaxCoordNum(self, val):
        """
        Set the maximum coordination number.
        
        """
        self.maxCoordNum = val

################################################################################
class VoronoiNeighboursSettingsDialog(GenericSettingsDialog):
    def __init__(self, mainWindow, title, parent=None):
        super(VoronoiNeighboursSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Voronoi neighbours"
        
        self.minVoroNebs = 0
        self.maxVoroNebs = 999
        
        groupLayout = self.addFilteringGroupBox(slot=self.filteringToggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minVoroNebsSpin = QtGui.QSpinBox()
        self.minVoroNebsSpin.setSingleStep(1)
        self.minVoroNebsSpin.setMinimum(0)
        self.minVoroNebsSpin.setMaximum(999)
        self.minVoroNebsSpin.setValue(self.minVoroNebs)
        self.minVoroNebsSpin.valueChanged[int].connect(self.setMinVoroNebs)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minVoroNebsSpin)
        groupLayout.addLayout(row)
        
        label = QtGui.QLabel("Max:")
        self.maxVoroNebsSpin = QtGui.QSpinBox()
        self.maxVoroNebsSpin.setSingleStep(1)
        self.maxVoroNebsSpin.setMinimum(0)
        self.maxVoroNebsSpin.setMaximum(999)
        self.maxVoroNebsSpin.setValue(self.maxVoroNebs)
        self.maxVoroNebsSpin.valueChanged[int].connect(self.setMaxVoroNebs)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxVoroNebsSpin)
        groupLayout.addLayout(row)
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMinVoroNebs(self, val):
        """
        Set the minimum Voronoi neighbours.
        
        """
        self.minVoroNebs = val

    def setMaxVoroNebs(self, val):
        """
        Set the maximum Voronoi neighbours.
        
        """
        self.maxVoroNebs = val

################################################################################
class VoronoiVolumeSettingsDialog(GenericSettingsDialog):
    """
    Settings for Voronoi volume filter
    
    """
    def __init__(self, mainWindow, title, parent=None):
        super(VoronoiVolumeSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Voronoi volume"
        
        self.minVoroVol = 0.0
        self.maxVoroVol = 9999.99
        
        groupLayout = self.addFilteringGroupBox(slot=self.filteringToggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minVoroVolSpin = QtGui.QDoubleSpinBox()
        self.minVoroVolSpin.setSingleStep(0.01)
        self.minVoroVolSpin.setMinimum(0.0)
        self.minVoroVolSpin.setMaximum(9999.99)
        self.minVoroVolSpin.setValue(self.minVoroVol)
        self.minVoroVolSpin.valueChanged[float].connect(self.setMinVoroVol)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minVoroVolSpin)
        groupLayout.addLayout(row)
        
        label = QtGui.QLabel("Max:")
        self.maxVoroVolSpin = QtGui.QDoubleSpinBox()
        self.maxVoroVolSpin.setSingleStep(0.01)
        self.maxVoroVolSpin.setMinimum(0.0)
        self.maxVoroVolSpin.setMaximum(9999.99)
        self.maxVoroVolSpin.setValue(self.maxVoroVol)
        self.maxVoroVolSpin.valueChanged[float].connect(self.setMaxVoroVol)
        
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxVoroVolSpin)
        groupLayout.addLayout(row)
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMinVoroVol(self, val):
        """
        Set the minimum Voronoi volume.
        
        """
        self.minVoroVol = val

    def setMaxVoroVol(self, val):
        """
        Set the maximum Voronoi volume.
        
        """
        self.maxVoroVol = val

################################################################################
class BondOrderSettingsDialog(GenericSettingsDialog):
    """
    Settings for bond order filter
    
    """
    def __init__(self, mainWindow, title, parent=None):
        super(BondOrderSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Bond order"
        
        self.minQ4 = 0.0
        self.maxQ4 = 99.99
        self.minQ6 = 0.0
        self.maxQ6 = 99.99
        self.maxBondDistance = 4.0
        self.filterQ4Enabled = False
        self.filterQ6Enabled = False
        
        label = QtGui.QLabel("Max bond distance:")
        self.maxBondDistanceSpin = QtGui.QDoubleSpinBox()
        self.maxBondDistanceSpin.setSingleStep(0.01)
        self.maxBondDistanceSpin.setMinimum(2.0)
        self.maxBondDistanceSpin.setMaximum(9.99)
        self.maxBondDistanceSpin.setValue(self.maxBondDistance)
        self.maxBondDistanceSpin.valueChanged[float].connect(self.setMaxBondDistance)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxBondDistanceSpin)
        
        self.newRow()
        groupLayout = self.addFilteringGroupBox(title="Filter Q4", slot=self.filterQ4Toggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minQ4Spin = QtGui.QDoubleSpinBox()
        self.minQ4Spin.setSingleStep(0.01)
        self.minQ4Spin.setMinimum(0.0)
        self.minQ4Spin.setMaximum(9999.99)
        self.minQ4Spin.setValue(self.minQ4)
        self.minQ4Spin.valueChanged[float].connect(self.setMinQ4)
         
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minQ4Spin)
        groupLayout.addLayout(row)
         
        label = QtGui.QLabel("Max:")
        self.maxQ4Spin = QtGui.QDoubleSpinBox()
        self.maxQ4Spin.setSingleStep(0.01)
        self.maxQ4Spin.setMinimum(0.0)
        self.maxQ4Spin.setMaximum(9999.99)
        self.maxQ4Spin.setValue(self.maxQ4)
        self.maxQ4Spin.valueChanged[float].connect(self.setMaxQ4)
         
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxQ4Spin)
        groupLayout.addLayout(row)
        
        self.newRow()
        groupLayout = self.addFilteringGroupBox(title="Filter Q6", slot=self.filterQ6Toggled, checked=False)
        
        label = QtGui.QLabel("Min:")
        self.minQ6Spin = QtGui.QDoubleSpinBox()
        self.minQ6Spin.setSingleStep(0.01)
        self.minQ6Spin.setMinimum(0.0)
        self.minQ6Spin.setMaximum(9999.99)
        self.minQ6Spin.setValue(self.minQ6)
        self.minQ6Spin.valueChanged[float].connect(self.setMinQ6)
         
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.minQ6Spin)
        groupLayout.addLayout(row)
         
        label = QtGui.QLabel("Max:")
        self.maxQ6Spin = QtGui.QDoubleSpinBox()
        self.maxQ6Spin.setSingleStep(0.01)
        self.maxQ6Spin.setMinimum(0.0)
        self.maxQ6Spin.setMaximum(9999.99)
        self.maxQ6Spin.setValue(self.maxQ6)
        self.maxQ6Spin.valueChanged[float].connect(self.setMaxQ6)
         
        row = QtGui.QHBoxLayout()
        row.addWidget(label)
        row.addWidget(self.maxQ6Spin)
        groupLayout.addLayout(row)
        
        self.addLinkToHelpPage("usage/analysis/filters/bond_order.html")
    
    def filterQ4Toggled(self, arg):
        """
        Filter Q4 toggled
        
        """
        self.filterQ4Enabled = arg
    
    def filterQ6Toggled(self, arg):
        """
        Filter Q4 toggled
        
        """
        self.filterQ6Enabled = arg
    
    def setMaxBondDistance(self, val):
        """
        Set the max bond distance
        
        """
        self.maxBondDistance = val
    
    def setMinQ4(self, val):
        """
        Set the minimum value for Q4
        
        """
        self.minQ4 = val

    def setMaxQ4(self, val):
        """
        Set the maximum value for Q4
        
        """
        self.maxQ4 = val
    
    def setMinQ6(self, val):
        """
        Set the minimum value for Q6
        
        """
        self.minQ6 = val

    def setMaxQ6(self, val):
        """
        Set the maximum value for Q6
        
        """
        self.maxQ6 = val

################################################################################

class AcnaSettingsDialog(GenericSettingsDialog):
    """
    Settings for adaptive common neighbour analysis
    
    """
    def __init__(self, mainWindow, title, parent=None):
        super(AcnaSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "ACNA"
        
        self.maxBondDistance = 5.0
        self.filteringEnabled = False
        
        label = QtGui.QLabel("Max bond distance:")
        self.maxBondDistanceSpin = QtGui.QDoubleSpinBox()
        self.maxBondDistanceSpin.setSingleStep(0.01)
        self.maxBondDistanceSpin.setMinimum(2.0)
        self.maxBondDistanceSpin.setMaximum(9.99)
        self.maxBondDistanceSpin.setValue(self.maxBondDistance)
        self.maxBondDistanceSpin.valueChanged[float].connect(self.setMaxBondDistance)
        
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(self.maxBondDistanceSpin)
        
        self.newRow()
        
        # structures group box
        grpLayout = self.addFilteringGroupBox(title="Filter by structure", slot=self.filteringToggled, checked=False)
        
        filterer = self.parent.filterer
        for i, structure in enumerate(filterer.knownStructures):
            cb = QtGui.QCheckBox(structure)
            cb.setChecked(True)
            cb.stateChanged.connect(functools.partial(self.visToggled, i))
            grpLayout.addWidget(cb)
        
        self.structureVisibility = np.ones(len(filterer.knownStructures), dtype=np.int32)
        
        self.addLinkToHelpPage("usage/analysis/filters/acna.html")
    
    def visToggled(self, index, checkState):
        """
        Visibility toggled for one structure type
        
        """
        if checkState == QtCore.Qt.Unchecked:
            self.structureVisibility[index] = 0
        else:
            self.structureVisibility[index] = 1
    
    def filteringToggled(self, arg):
        """
        Filtering toggled
        
        """
        self.filteringEnabled = arg
    
    def setMaxBondDistance(self, val):
        """
        Set the max bond distance
        
        """
        self.maxBondDistance = val

################################################################################

class TemperaturePlaneSettingsDialog(GenericSettingsDialog):
    """
    Settings for 'temperature plane'
    
    """
    def __init__(self, mainWindow, title, parent=None):
        super(TemperaturePlaneSettingsDialog, self).__init__(title, parent)
        
        self.filterType = "Temperature plane"
        
        # settings
        self.planeAxis = 0
        self.planeLocation = 20.0
        self.approxBoxWidth = 5.0
        
        label = QtGui.QLabel("Plane:")
        combo = QtGui.QComboBox()
        combo.addItems(["x", "y", "z"])
        combo.setCurrentIndex(self.planeAxis)
        combo.currentIndexChanged[int].connect(self.planeAxisChanged)
        label2 = QtGui.QLabel(" = ")
        planeSpin = QtGui.QDoubleSpinBox()
        planeSpin.setSingleStep(0.1)
        planeSpin.setMinimum(0.0)
        planeSpin.setMaximum(999.9)
        planeSpin.setValue(self.planeLocation)
        planeSpin.valueChanged[float].connect(self.planeLocationChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(combo)
        row.addWidget(label2)
        row.addWidget(planeSpin)
        
        label = QtGui.QLabel("Approx box width:")
        boxWidthSpin = QtGui.QDoubleSpinBox()
        boxWidthSpin.setSingleStep(0.1)
        boxWidthSpin.setMinimum(3.0)
        boxWidthSpin.setMaximum(10.0)
        boxWidthSpin.setValue(self.approxBoxWidth)
        boxWidthSpin.valueChanged[float].connect(self.boxWidthChanged)
        
        row = self.newRow()
        row.addWidget(label)
        row.addWidget(boxWidthSpin)
        
        #TODO: where to set min/max for scalar bar!
        
    
    def boxWidthChanged(self, val):
        """
        Box width changed
        
        """
        self.approxBoxWidth = val
    
    def planeLocationChanged(self, val):
        """
        Plane location changed
        
        """
        self.planeLocation = val
    
    def planeAxisChanged(self, index):
        """
        Plane axis changed
        
        """
        self.planeAxis = index
