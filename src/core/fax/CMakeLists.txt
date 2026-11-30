add_library(fax STATIC
  fax.cc
  fax_form.cc
  fax_fit.cc
)

target_link_libraries(fax PUBLIC
  arts_options
  matpack
  species
  species_tags
  atm
  lbl
  absorption
  jacobian
  rtepack
  xml_io
)

target_include_directories(fax PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(test)
