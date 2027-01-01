CXX := em++
EIGEN ?= /usr/include/eigen3
OBJ := ../build/web-obj
OUT := ../build/web
export EM_CACHE ?= $(abspath ../build/wasm-cache)
FLAGS := -std=c++17 -O3 -fexceptions
CRYSTAL_GEOMETRY_SOURCE_DIR ?= ../vendor/crystal-geometry
CPPFLAGS := -I$(CRYSTAL_GEOMETRY_SOURCE_DIR)/include -Iinclude -I../include -isystem $(EIGEN) -MMD -MP
SHARED := common model ewald pyrochlore spin-waves solver bridge
OBJECTS := $(addprefix $(OBJ)/,$(addsuffix .o,$(SHARED) geometry bubbles mori thermal equal_time free_energy quartic_response bubbles_cpu))
LINK_FLAGS := --no-entry -sMODULARIZE -sEXPORT_NAME=swim_module \
    -sENVIRONMENT=worker,node -sSINGLE_FILE -sALLOW_MEMORY_GROWTH \
    -sSTACK_SIZE=4MB -sINITIAL_MEMORY=32MB -sMAXIMUM_MEMORY=1GB \
    -sEXPORTED_RUNTIME_METHODS=HEAPF64,UTF8ToString,stringToNewUTF8 \
    -sEXPORTED_FUNCTIONS=_free
NOTICES := ../LICENSE $(CRYSTAL_GEOMETRY_SOURCE_DIR)/LICENSE ../licenses/randutils.txt ../licenses/apache-2.0.txt

.PHONY: worker solver
worker: $(OUT)/swim.js
solver: $(OBJ)/solver.cjs

$(OUT)/swim.js: $(OBJ)/solver.cjs engine.js client.js bundle.py $(NOTICES) | $(OUT)
	python3 bundle.py $(OBJ)/solver.cjs $@ $(NOTICES)

$(OBJ)/solver.cjs: $(OBJECTS)
	$(CXX) $(FLAGS) $^ $(LINK_FLAGS) -o $@

$(OBJ)/bridge.o: bridge.cpp
$(OBJ)/geometry.o: $(CRYSTAL_GEOMETRY_SOURCE_DIR)/geometry.cpp
$(filter-out $(OBJ)/bridge.o $(OBJ)/geometry.o,$(OBJECTS)): $(OBJ)/%.o: ../%.cpp
$(OBJECTS): worker.mk | $(OBJ)
	$(CXX) $(FLAGS) $(CPPFLAGS) -DNDEBUG -I.. -c $(filter %.cpp,$^) -o $@

$(OBJ) $(OUT):
	mkdir -p $@ "$(EM_CACHE)"

-include $(OBJECTS:.o=.d)
