add_executable(test_fax test_fax.cpp)
target_link_libraries(test_fax PUBLIC fax matpack)
add_test(NAME "cpp.fast.fax.test_fax" COMMAND test_fax)
add_dependencies(check-deps test_fax)
