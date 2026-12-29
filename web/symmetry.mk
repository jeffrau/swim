# Delegate the complete protocol and classic script to crystal-symmetry.
# Keep outputs outside the snapshot and separate local overrides from the pin.
CRYSTAL_SYMMETRY_SOURCE_DIR ?= ../vendor/crystal-symmetry
source := $(abspath $(CRYSTAL_SYMMETRY_SOURCE_DIR))
build := $(abspath ../build)
cache := $(build)/crystal-$(shell printf '%s' "$(source)" | cksum | cut -d' ' -f1)
export EM_CACHE ?= $(build)/wasm-cache
.PHONY: all
all:
	$(MAKE) -C "$(source)/web" -f symmetry.mk OBJ="$(cache)/obj" \
	  OUT="$(cache)/crystal-symmetry.js" LEGACY="$(cache)/swim-symmetry.js"
	mkdir -p "$(build)/web"
	cp "$(cache)/swim-symmetry.js" "$(build)/web/swim-symmetry.js"
